"""
PhFit-style acyclic PH fitting.

Re-implementation of the body-fitting part of
    A. Horvath and M. Telek, "PhFit: A general phase-type fitting tool",
    TOOLS 2002, LNCS 2324, pp. 82-91.

What is reproduced
  * Model: acyclic PH of order n in the first canonical form (CF1, Cumani 1982):
        T = upper-bidiagonal, -lam_1, ..., -lam_n on the diagonal,
        lam_i on the super-diagonal, 0 < lam_1 <= lam_2 <= ... <= lam_n,
        alpha an arbitrary probability vector.  2n-1 free parameters, no
        non-identifiability inside the canonical form.
  * Objective: one of the three PhFit distance measures between the target f
    and the fitted f_hat over [0, x_max]
        'relent'   : relative entropy  int f ln(f / f_hat) dx
                     (for a trace: the empirical version = negative
                      log-likelihood of the binned samples)
        'pdf_area' : int |f - f_hat| dx
        'cdf_area' : int |F - F_hat| dx
  * Input: a known distribution (a PH (alpha, T), or pdf/cdf callables) or a
    trace of samples.

What is NOT reproduced (be explicit about this in the paper)
  * The original optimizer.  Here: many random CF1 starts optimized in parallel
    with Adam, then the best ones are polished with L-BFGS.  This is at least as
    strong as a single-start local search, so it does not handicap PhFit.
  * The separate heavy-tail fitting (hyper-exponential tail glued to the
    body) that PhFit offers for heavy-tailed targets.

Every fit records wall-clock and CPU time per stage.
"""

import math
import time

import numpy as np
import torch

DISTANCES = ("relent", "pdf_area", "cdf_area")
_TINY = 1e-300


# ----------------------------------------------------------------------------
# PH evaluation on a uniform grid
# ----------------------------------------------------------------------------

def ph_grid(alpha, T, h, n_points, block=None):
    """PDF and CDF of PH(alpha, T) at x_k = k*h, k = 0..n_points-1.

    alpha: (B, n), T: (B, n, n) torch tensors.  Uses one matrix exponential
    E = exp(T h) and blocked powers, so the cost is O(sqrt(G)) matrix products
    instead of G matrix exponentials.  Differentiable.
    Returns f, F of shape (B, n_points).
    """
    B, n = alpha.shape
    if block is None:
        block = max(8, int(math.sqrt(n_points)))
    E = torch.matrix_exp(T * h)
    eye = torch.eye(n, dtype=T.dtype, device=T.device).expand(B, n, n)
    pows = [eye]
    for _ in range(block - 1):
        pows.append(pows[-1] @ E)
    Pw = torch.stack(pows, 1)                       # (B, block, n, n)
    E_block = pows[-1] @ E                          # E^block
    n_blocks = -(-n_points // block)
    starts = [alpha]
    for _ in range(n_blocks - 1):
        starts.append((starts[-1].unsqueeze(1) @ E_block).squeeze(1))
    S = torch.stack(starts, 1)                      # (B, n_blocks, n)
    P = torch.einsum("bjn,bink->bjik", S, Pw).reshape(B, n_blocks * block, n)
    P = P[:, :n_points]                             # (B, G, n) transient probs
    exit_vec = -T.sum(-1)                           # (B, n)
    f = torch.einsum("bgn,bn->bg", P, exit_vec)
    F = 1.0 - P.sum(-1)
    return f, F


def _trap_weights(n_points, h, dtype=np.float64):
    w = np.full(n_points, h, dtype=dtype)
    w[0] = w[-1] = h / 2
    return w


# ----------------------------------------------------------------------------
# Targets
# ----------------------------------------------------------------------------

class Target:
    """Target distribution sampled on the uniform grid x_k = k*h.

    f, F    : target PDF / CDF on the grid
    w_rel   : weights of -sum w_k log f_hat(x_k) for the relative entropy
              (trapezoid * f for a distribution, bin fractions for a trace)
    entropy : sum w_k log f_k, so relent = entropy - sum w_k log f_hat_k
    """

    def __init__(self, x_max, f, F, mean, w_rel=None, kind="dist"):
        self.n_points = len(f)
        self.h = x_max / (self.n_points - 1)
        self.x = np.linspace(0.0, x_max, self.n_points)
        self.x_max = x_max
        self.f = np.asarray(f, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.float64)
        self.mean = float(mean)
        self.trap = _trap_weights(self.n_points, self.h)
        self.w_rel = self.trap * self.f if w_rel is None else np.asarray(w_rel, np.float64)
        pos = self.w_rel > 0
        self.entropy = float(np.sum(self.w_rel[pos] * np.log(np.maximum(self.f[pos], _TINY))))
        self.kind = kind

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_ph(cls, alpha, T, n_points=2001, tail=1e-5, x_max=None):
        alpha = np.asarray(alpha, np.float64).reshape(1, -1)
        T = np.asarray(T, np.float64)
        n = T.shape[0]
        mean = float((alpha @ np.linalg.solve(-T, np.ones(n)))[0])
        if x_max is None:
            x_max = _ph_quantile_bound(alpha, T, mean, tail)
        h = x_max / (n_points - 1)
        with torch.no_grad():
            f, F = ph_grid(torch.tensor(alpha), torch.tensor(T)[None], h, n_points)
        return cls(x_max, f[0].numpy(), F[0].numpy(), mean)

    @classmethod
    def from_callables(cls, pdf, cdf, mean, x_max, n_points=2001):
        x = np.linspace(0.0, x_max, n_points)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.asarray(pdf(x), np.float64)
            bad = ~np.isfinite(f)          # e.g. f(0) = inf for Weibull c < 1
            if bad.any():                  # use the bin average near the pole
                h = x_max / (n_points - 1)
                xb = x[bad] + h / 2
                f[bad] = (cdf(xb) - cdf(x[bad])) / (h / 2)
        return cls(x_max, f, cdf(x), mean)

    @classmethod
    def from_samples(cls, samples, n_points=2001, q=0.9999):
        """Trace target.  relent becomes the binned negative log-likelihood;
        f is the histogram density, F the empirical CDF."""
        s = np.sort(np.asarray(samples, np.float64))
        x_max = float(np.quantile(s, q))
        h = x_max / (n_points - 1)
        edges = np.concatenate(([0.0], (np.arange(n_points - 1) + 0.5) * h, [np.inf]))
        counts, _ = np.histogram(s, bins=edges)
        w = counts / len(s)
        widths = np.diff(edges)
        widths[-1] = h / 2
        f = w / widths
        x = np.linspace(0.0, x_max, n_points)
        F = np.searchsorted(s, x, side="right") / len(s)
        return cls(x_max, f, F, s.mean(), w_rel=w, kind="trace")


def _ph_quantile_bound(alpha, T, mean, tail):
    """Smallest x on a doubling sequence with P(X > x) < tail."""
    from scipy.linalg import expm
    x = 4.0 * mean
    for _ in range(60):
        if float((alpha @ expm(T * x) @ np.ones(T.shape[0]))[0]) < tail:
            return x
        x *= 1.5
    return x


# ----------------------------------------------------------------------------
# CF1 parametrization
# ----------------------------------------------------------------------------

class CF1Params(torch.nn.Module):
    """B independent CF1 APHs of order n with bounded, ordered rates.

    alpha = softmax(r)
    p     = cumsum(softmax(u))[:n]          (u has n+1 entries, last = slack)
    lam_k = lam_min * (lam_max / lam_min) ** p_k

    so lam_min < lam_1 <= ... <= lam_n < lam_max.  lam_max is tied to the grid
    step (a phase faster than ~1/h is not resolved by the grid and lets the
    optimizer hide density between grid points).
    """

    def __init__(self, r, u, lam_min, lam_max):
        super().__init__()
        self.r = torch.nn.Parameter(r)
        self.u = torch.nn.Parameter(u)
        self.log_lmin = math.log(lam_min)
        self.log_ratio = math.log(lam_max / lam_min)

    def rates(self):
        p = torch.cumsum(torch.softmax(self.u, 1), 1)[:, :-1]
        return torch.exp(self.log_lmin + self.log_ratio * p)

    def forward(self):
        alpha = torch.softmax(self.r, 1)
        lam = self.rates()
        T = torch.diag_embed(-lam) + torch.diag_embed(lam[:, :-1], offset=1)
        return alpha, T


def cf1_matrices(alpha, lam):
    lam = np.asarray(lam, np.float64)
    T = np.diag(-lam) + np.diag(lam[:-1], 1)
    return np.asarray(alpha, np.float64), T


def _init_starts(n, B, mean, lam_min, lam_max, rng):
    """Random CF1 starts, rescaled so that every start has the target mean.

    1/2: alpha ~ Dirichlet(1); 1/4: mass on the first phase (Erlang-like);
    1/4: mass on a few random phases.  Rates: base rate times a random
    non-decreasing profile, clipped into (lam_min, lam_max)."""
    r = np.empty((B, n))
    u = np.empty((B, n + 1))
    lo, ratio = math.log(lam_min), math.log(lam_max / lam_min)
    for b in range(B):
        kind = b % 4
        if kind in (0, 1):
            a = rng.dirichlet(np.ones(n))
        elif kind == 2:
            a = np.full(n, 1e-3)
            a[0] = 1.0
        else:
            a = np.full(n, 1e-3)
            a[rng.choice(n, size=rng.integers(1, min(n, 5) + 1), replace=False)] = rng.random()
        a /= a.sum()
        spread = rng.choice([0.0, 0.1, 1.0, 5.0])
        lam = np.cumsum(np.concatenate(([1.0], rng.random(n - 1) * spread / n)))
        tail_sum = np.cumsum((1.0 / lam)[::-1])[::-1]       # sum_{i>=k} 1/lam_i
        lam *= float(a @ tail_sum) / mean                    # match the mean
        p = np.clip((np.log(lam) - lo) / ratio, 1e-4, 1 - 1e-4)
        p = np.maximum.accumulate(p)
        inc = np.diff(np.concatenate(([0.0], p, [1.0])))
        r[b] = np.log(np.maximum(a, 1e-8))
        u[b] = np.log(np.maximum(inc, 1e-8))
    return r, u


# ----------------------------------------------------------------------------
# Objectives
# ----------------------------------------------------------------------------

def _smooth_abs(x, eps):
    return torch.sqrt(x * x + eps * eps)


def distance(f_hat, F_hat, tgt_t, kind, smooth=0.0):
    """Per-start distance (B,).  relent excludes the constant target entropy
    when compared across starts; add tgt.entropy to report it."""
    if kind == "relent":
        return -(tgt_t["w_rel"] * torch.log(f_hat.clamp_min(_TINY))).sum(-1)
    if kind == "pdf_area":
        diff = f_hat - tgt_t["f"]
    elif kind == "cdf_area":
        diff = F_hat - tgt_t["F"]
    else:
        raise ValueError(kind)
    a = _smooth_abs(diff, smooth) if smooth > 0 else diff.abs()
    return (tgt_t["trap"] * a).sum(-1)


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------

class _Timer:
    def __init__(self):
        self.stages = {}

    def stage(self, name):
        timer = self

        class _Ctx:
            def __enter__(self_):
                self_.w, self_.c = time.perf_counter(), time.process_time()

            def __exit__(self_, *exc):
                timer.stages[name] = {"wall_s": time.perf_counter() - self_.w,
                                      "cpu_s": time.process_time() - self_.c}
        return _Ctx()


def fit_phfit(target, n, dist="relent", n_starts=64, adam_steps=1500, lr=0.05,
              n_polish=4, polish_iters=300, seed=0, device="cpu", verbose=False,
              lam_min=None, lam_max=None):
    """Fit a CF1 APH of order n to `target` with PhFit distance `dist`.

    Returns a dict with alpha, T (numpy, CF1 form), lam, the reported distance
    (relent includes the target entropy, i.e. it is the true relative entropy
    on the grid), and per-stage wall/CPU times.

    Rates are confined to (lam_min, lam_max); defaults 1e-3/mean and 1/h
    (h = grid step), i.e. every phase is resolved by the evaluation grid.
    """
    if dist not in DISTANCES:
        raise ValueError(f"dist must be one of {DISTANCES}")
    timer = _Timer()
    dt = torch.float64
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tg = {k: torch.tensor(getattr(target, k), dtype=dt, device=device)
          for k in ("f", "F", "trap", "w_rel")}
    smooth = 1e-6 * max(1.0, float(np.max(target.f)))
    lam_min = 1e-3 / target.mean if lam_min is None else lam_min
    lam_max = 1.0 / target.h if lam_max is None else lam_max

    def make(r_, u_):
        return CF1Params(r_, u_, lam_min, lam_max)

    def evaluate(params, smooth_eps):
        alpha, T = params()
        f_hat, F_hat = ph_grid(alpha, T, target.h, target.n_points)
        return distance(f_hat, F_hat, tg, dist, smooth_eps)

    # -- stage 1: parallel multi-start Adam --------------------------------
    with timer.stage("adam"):
        r, u = _init_starts(n, n_starts, target.mean, lam_min, lam_max, rng)
        params = make(*(torch.tensor(v, dtype=dt, device=device) for v in (r, u)))
        opt = torch.optim.Adam(params.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, adam_steps, eta_min=lr * 0.01)
        best_val = torch.full((n_starts,), float("inf"), dtype=dt, device=device)
        best_state = [p.detach().clone() for p in params.parameters()]
        for step in range(adam_steps):
            opt.zero_grad()
            vals = evaluate(params, smooth)
            bad = ~torch.isfinite(vals)
            loss = torch.where(bad, torch.zeros_like(vals), vals).sum()
            loss.backward()
            for p in params.parameters():
                if p.grad is not None:
                    p.grad[bad] = 0.0
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            with torch.no_grad():
                better = torch.isfinite(vals) & (vals < best_val)
                best_val = torch.where(better, vals.detach(), best_val)
                for bs, p in zip(best_state, params.parameters()):
                    bs[better] = p.detach()[better]
            opt.step()
            sched.step()
            if verbose and step % 250 == 0:
                print(f"  adam {step:5d}  best {best_val.min().item():.6g}")

    # -- stage 2 (all starts): one batched L-BFGS on the sum of the
    # independent per-start objectives; every start's result is returned ----
    if n_polish is None or n_polish >= n_starts:
        with timer.stage("lbfgs"):
            p_all = make(*(bs.clone() for bs in best_state))
            lb = torch.optim.LBFGS(p_all.parameters(), lr=1.0, max_iter=polish_iters,
                                   line_search_fn="strong_wolfe",
                                   tolerance_grad=1e-12, tolerance_change=1e-14)

            def closure_all():
                lb.zero_grad()
                v = evaluate(p_all, smooth)
                v = torch.where(torch.isfinite(v), v, torch.zeros_like(v)).sum()
                v.backward()
                return v
            try:
                lb.step(closure_all)
            except RuntimeError:
                pass
            with torch.no_grad():
                p_pre = make(*best_state)
                v_post = evaluate(p_all, 0.0)
                v_pre = evaluate(p_pre, 0.0)
                use_post = torch.isfinite(v_post) & (v_post <= v_pre)
                vals = torch.where(use_post, v_post, v_pre)
                al = torch.where(use_post[:, None], torch.softmax(p_all.r, 1),
                                 torch.softmax(p_pre.r, 1)).cpu().numpy()
                la = torch.where(use_post[:, None], p_all.rates(), p_pre.rates()).cpu().numpy()
        vals = vals.cpu().numpy()
        const = target.entropy if dist == "relent" else 0.0
        b = int(np.nanargmin(vals))
        alpha, T = cf1_matrices(al[b], la[b])
        total = {k: sum(s[k] for s in timer.stages.values()) for k in ("wall_s", "cpu_s")}
        return {"alpha": alpha, "T": T, "lam": la[b], "dist": dist, "n": n,
                "lam_bounds": (lam_min, lam_max), "distance": float(vals[b] + const),
                "all_alpha": al, "all_lam": la, "all_distance": vals + const,
                "times": {**timer.stages, "total": total}}

    # -- stage 2: L-BFGS polish of the best few starts ---------------------
    with timer.stage("lbfgs"):
        order = torch.argsort(best_val)[:n_polish].tolist()
        results = []
        for b in order:
            p1 = make(*(bs[b:b + 1].clone() for bs in best_state))
            lb = torch.optim.LBFGS(p1.parameters(), lr=1.0, max_iter=polish_iters,
                                   line_search_fn="strong_wolfe",
                                   tolerance_grad=1e-12, tolerance_change=1e-14)

            def closure():
                lb.zero_grad()
                v = evaluate(p1, smooth).sum()
                v.backward()
                return v
            try:
                lb.step(closure)
            except RuntimeError:
                pass
            with torch.no_grad():
                v = evaluate(p1, 0.0).item()
                v0 = evaluate(make(*(bs[b:b + 1] for bs in best_state)), 0.0).item()
            if not np.isfinite(v) or v > v0:          # polish made it worse
                p1 = make(*(bs[b:b + 1].clone() for bs in best_state))
                v = v0
            results.append((v, p1))
        v_best, p_best = min(results, key=lambda t: t[0])

    with torch.no_grad():
        alpha = torch.softmax(p_best.r, 1)[0].cpu().numpy()
        lam = p_best.rates()[0].cpu().numpy()
    alpha, T = cf1_matrices(alpha, lam)
    reported = v_best + target.entropy if dist == "relent" else v_best
    total = {k: sum(s[k] for s in timer.stages.values()) for k in ("wall_s", "cpu_s")}
    return {"alpha": alpha, "T": T, "lam": lam, "dist": dist, "n": n,
            "lam_bounds": (lam_min, lam_max),
            "distance": float(reported), "times": {**timer.stages, "total": total}}


# ----------------------------------------------------------------------------
# Evaluation (same definitions as in the paper text)
# ----------------------------------------------------------------------------

def shape_metrics(alpha, T, target):
    """EMD = int |F - F_hat| dx,  TV = 0.5 int |f - f_hat| dx,
    max deviation = max |f - f_hat|, on the target grid.  Works for any PH."""
    with torch.no_grad():
        f_hat, F_hat = ph_grid(torch.tensor(np.asarray(alpha, np.float64)).reshape(1, -1),
                               torch.tensor(np.asarray(T, np.float64))[None],
                               target.h, target.n_points)
    f_hat, F_hat = f_hat[0].numpy(), F_hat[0].numpy()
    return {"emd": float(np.sum(target.trap * np.abs(F_hat - target.F))),
            "tv": float(0.5 * np.sum(target.trap * np.abs(f_hat - target.f))),
            "max_dev": float(np.max(np.abs(f_hat - target.f))),
            "fit_mean": float(ph_mean(alpha, T))}


def ph_mean(alpha, T):
    alpha, T = np.asarray(alpha, np.float64), np.asarray(T, np.float64)
    return alpha @ np.linalg.solve(-T, np.ones(len(alpha)))
