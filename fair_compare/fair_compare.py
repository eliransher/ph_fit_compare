"""
Equal-starts comparison of PhFit, Okamura EM (mapfit) and SPEM-Fit on one trace.

Every method gets K independent starts on the same trace and the same PH size.
Each start is stored with
  * its own training objective (what the method itself would use to pick a
    winner): PhFit binned relative entropy, EM log-likelihood per sample;
  * one common objective computed the same way for every fit: the binned
    negative log-likelihood of the trace on PhFit's grid ("common_nll");
  * the paper's metrics against the trace KDE on [0, 5] (common/metrics.py);
  * corrected metrics against the trace histogram / empirical CDF
    (EMD = int|F-F^|, TV = 1/2 int|f-f^|);
  * CPU and wall time.

    python fair_compare.py phfit   --group cox_trace --ix 0 --n 20 --k 250
    python fair_compare.py okamura --model ph  ...   --workers 12
    python fair_compare.py spem    --variant paper ...
    python fair_compare.py report  --group cox_trace --ix 0 --n 20
"""
import argparse
import ctypes
import os
import pickle
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (os.path.join(REPO, "common"), os.path.join(REPO, "phfit"), os.path.join(REPO, "okamura")):
    sys.path.insert(0, p)
from phfit import Target, fit_phfit, ph_grid, shape_metrics, ph_mean, cf1_matrices  # noqa: E402
from metrics import DistributionShapeCompareMetrics                                 # noqa: E402
from trace_utils import PointExtrctorPDFCDF                                         # noqa: E402

def _find_spem():
    """$SPEMFIT, else the Linux build (spemfit/build_linux), else the Windows build."""
    cands = [os.environ.get("SPEMFIT", ""),
             os.path.join(REPO, "spemfit", "build_linux", "spemfit"),
             os.path.join(REPO, "spemfit", "build_win", "spemfit.exe")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return cands[1]


SPEM = _find_spem()
DATA = os.path.join(REPO, "data")
# cores given by the scheduler (SLURM), else a modest default
NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None


# ----------------------------------------------------------------------------
# data and evaluation
# ----------------------------------------------------------------------------

def load_trace(group, ix):
    with open(os.path.join(DATA, group + ".pkl"), "rb") as f:
        return np.asarray(pickle.load(f)[ix], np.float64)


class Evaluator:
    def __init__(self, trace):
        self.tgt = Target.from_samples(trace)
        kde = PointExtrctorPDFCDF(trace, minx=0, maxx=5, kde_bandwidth=.02)
        self.kx = kde.x.flatten()
        self.kpdf = np.clip(np.asarray(kde.pdf).flatten(), 0, None)
        self.kh = self.kx[1] - self.kx[0]

    def __call__(self, alpha, T):
        alpha = np.asarray(alpha, np.float64).reshape(-1)
        T = np.asarray(T, np.float64)
        out = {}
        with torch.no_grad():
            a_, T_ = torch.tensor(alpha)[None], torch.tensor(T)[None]
            f_hat, _ = ph_grid(a_, T_, self.tgt.h, self.tgt.n_points)
            fk, _ = ph_grid(a_, T_, self.kh, len(self.kx))
        f_hat = f_hat[0].numpy()
        pos = self.tgt.w_rel > 0
        out["common_nll"] = float(-np.sum(self.tgt.w_rel[pos] *
                                          np.log(np.maximum(f_hat[pos], 1e-300))))
        pm = DistributionShapeCompareMetrics(
            x=self.kx, y_orig=self.kpdf, y_fit=np.clip(fk[0].numpy(), 0, None)).get_all_metrics()
        out["paper_W"] = float(pm["Wasserstein"])
        out["paper_TV"] = float(pm["Total variation (mean abs)"])
        out["paper_maxdev"] = float(pm["Max deviation"])
        m = shape_metrics(alpha, T, self.tgt)
        out.update(emd=m["emd"], tv=m["tv"], max_dev=m["max_dev"], fit_mean=m["fit_mean"])
        return out


# Every per-start CSV row is written with one fixed column layout (good and
# failed starts alike), so a file whose first row is a failure stays readable.
EV_COLS = ["common_nll", "paper_W", "paper_TV", "paper_maxdev", "emd", "tv", "max_dev", "fit_mean"]
ROW_COLS = {
    "spem": ["method", "variant", "start", "own_obj", "iter", "converged", "cpu_s", "wall_s",
             "structure"] + EV_COLS + ["error"],
    "okamura": ["method", "variant", "start", "own_obj", "llf", "iter", "converged", "cpu_s", "wall_s",
                "structure"] + EV_COLS + ["error"],
}


def append_row(path, row, kind):
    cols = ROW_COLS[kind]
    fresh = not os.path.exists(path) or os.path.getsize(path) == 0
    if not fresh:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        hdr = lines[0].rstrip("\r\n").split(",")
        if hdr == cols[:-1]:
            # file from before the fixed layout (all good rows, no error column):
            # add the column to the header; the old rows just leave it empty
            lines[0] = ",".join(cols) + "\n"
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.writelines(lines)
        elif hdr != cols:
            raise RuntimeError(f"{path} has an old mixed column layout; run hpc_tau/repair_csv.py first")
    pd.DataFrame([row]).reindex(columns=cols).to_csv(path, mode="a", header=fresh, index=False)


def done_starts(path):
    """Starts already in a per-start CSV (good or failed); tolerant of an empty file."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    try:
        return set(pd.read_csv(path, on_bad_lines="skip", usecols=["start"]).start)
    except (pd.errors.EmptyDataError, ValueError):
        return set()


def out_dir(a):
    d = os.path.join(a.results, f"{a.group}_{a.ix}_n{a.n}")
    os.makedirs(d, exist_ok=True)
    return d


# ----------------------------------------------------------------------------
# CPU time of a finished child process (Windows)
# ----------------------------------------------------------------------------

class _FT(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]


def run_timed(cmd, env=None, timeout=None):
    """Run cmd; return (returncode, stdout, stderr, wall_s, cpu_s).
    cpu_s is the child's own user+system time (per process, so it is correct
    when several children run at once)."""
    if os.name != "nt":
        import tempfile
        with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
            t0 = time.perf_counter()
            p = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True, env=env)
            _, status, ru = os.wait4(p.pid, 0)
            wall = time.perf_counter() - t0
            p.returncode = os.waitstatus_to_exitcode(status)
            fo.seek(0), fe.seek(0)
            return p.returncode, fo.read(), fe.read(), wall, ru.ru_utime + ru.ru_stime
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    so, se = p.communicate(timeout=timeout)
    wall = time.perf_counter() - t0
    cpu = float("nan")
    if os.name == "nt":
        c, e, k, u = _FT(), _FT(), _FT(), _FT()
        if ctypes.windll.kernel32.GetProcessTimes(int(p._handle), ctypes.byref(c), ctypes.byref(e),
                                                  ctypes.byref(k), ctypes.byref(u)):
            cpu = sum(((x.hi << 32) | x.lo) for x in (k, u)) * 1e-7
    return p.returncode, so, se, wall, cpu


def save_fits(d, name, fits):
    """Merge {start: (alpha, T)} into <d>/fits/<name>.npz (one file per method,
    not one per start: keeps the file count small on a cluster)."""
    path = os.path.join(d, "fits", name + ".npz")
    store = dict(np.load(path)) if os.path.exists(path) else {}
    for s, (al, T) in fits.items():
        store[f"alpha_{s:03d}"] = np.asarray(al)
        store[f"T_{s:03d}"] = np.asarray(T)
    np.savez_compressed(path, **store)


# ----------------------------------------------------------------------------
# PhFit: K starts in one batch
# ----------------------------------------------------------------------------

def cmd_phfit(a):
    torch.set_num_threads(a.threads)
    trace = load_trace(a.group, a.ix)
    ev = Evaluator(trace)
    t0 = time.perf_counter()
    res = fit_phfit(ev.tgt, a.n, dist="relent", n_starts=a.k, adam_steps=a.steps,
                    n_polish=None, polish_iters=a.polish_iters, seed=a.seed)
    wall = time.perf_counter() - t0
    tt = res["times"]
    rows = []
    for s in range(a.k):
        al, T = cf1_matrices(res["all_alpha"][s], res["all_lam"][s])
        r = {"method": "phfit", "variant": "cf1_relent", "start": s,
             "own_obj": float(res["all_distance"][s]),    # lower is better
             # the batch shares its cost: report the per-start share
             "cpu_s": tt["total"]["cpu_s"] / a.k, "wall_s": wall / a.k,
             "structure": ""}
        r.update(ev(al, T))
        rows.append(r)
    # every start's CF1 parameters in one file (T = cf1_matrices(alpha, lam))
    np.savez_compressed(os.path.join(out_dir(a), "fits", "phfit_cf1_relent.npz"),
                        alpha=res["all_alpha"], lam=res["all_lam"])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir(a), "phfit.csv"), index=False)
    print(f"phfit K={a.k}: batch wall {wall:.0f}s cpu {tt['total']['cpu_s']:.0f}s "
          f"(adam {tt['adam']['wall_s']:.0f}s, lbfgs {tt['lbfgs']['wall_s']:.0f}s)")


# ----------------------------------------------------------------------------
# Okamura EM: K seeds, one R process each
# ----------------------------------------------------------------------------

def cmd_okamura(a):
    from okamura import fit_okamura
    trace = load_trace(a.group, a.ix)
    ev = Evaluator(trace)
    variant = a.model + ("_binned" if a.binned else "")
    path = os.path.join(out_dir(a), f"okamura_{variant}.csv")
    done = done_starts(path)
    todo = [s for s in range(a.k) if s not in done]
    if a.binned:
        # the same bins as PhFit's binned likelihood (Target.from_samples)
        h = ev.tgt.h
        edges = np.concatenate(([0.0], (np.arange(ev.tgt.n_points - 1) + 0.5) * h, [np.inf]))
        counts, _ = np.histogram(trace, bins=edges)
        data = {"grouped": (edges, counts)}
    else:
        data = {"samples": trace}
    fits, pending = {}, {}

    def one(s):
        t0 = time.perf_counter()
        r = fit_okamura(a.model, a.n, maxiter=a.maxiter, seed=s + 1,
                        shape_method=a.shape_method, ubound=a.ubound, **data)
        fits[s] = (r["alpha"], r["T"])
        row = {"method": "okamura", "variant": variant, "start": s,
               "own_obj": -r["llf"] / len(trace),       # -llf per sample, lower is better
               "llf": r["llf"], "iter": r["iter"], "converged": r["converged"],
               "cpu_s": r["times"]["em_cpu_s"], "wall_s": time.perf_counter() - t0,
               "structure": r["shape"]}
        row.update(ev(r["alpha"], r["T"]))
        return row

    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(one, s): s for s in todo}
        for i, fu in enumerate(as_completed(futs)):
            try:
                row = fu.result()
            except Exception as e:                      # keep failures visible
                row = {"method": "okamura", "variant": variant, "start": futs[fu],
                       "error": str(e)[-300:]}
            append_row(path, row, "okamura")
            print(f"okamura {a.model} {i + 1}/{len(todo)} start={row['start']} "
                  f"own={row.get('own_obj', float('nan')):.6f} W={row.get('paper_W', float('nan')):.5f} "
                  f"conv={row.get('converged')} cpu={row.get('cpu_s', float('nan')):.1f}s", flush=True)
            if futs[fu] in fits:
                pending[futs[fu]] = fits.pop(futs[fu])
            if len(pending) >= 25:
                save_fits(out_dir(a), f"okamura_{variant}", pending)
                pending.clear()
    save_fits(out_dir(a), f"okamura_{variant}", pending)


# ----------------------------------------------------------------------------
# SPEM-Fit: K runs, one process each
# ----------------------------------------------------------------------------

def parse_spem(path):
    txt = open(path, encoding="utf-8", errors="replace").read().splitlines()
    A = txt[0].split("=", 1)[1].strip().strip("[]")
    A = np.array([[float(v) for v in row.split(",")] for row in A.split(";")])
    al = np.array([float(v) for v in txt[1].split("=", 1)[1].strip().strip("[]").split(",")])
    return al, A


def spem_orders(variant, n, rng):
    if variant == "paper":            # EM_runs_paper: 5 blocks (10 for n>=50), each >= 2
        nb = 5 if n <= 20 else 10
        return list(2 + rng.multinomial(n - 2 * nb, np.ones(nb) / nb))
    if variant == "free":             # any number of branches, sizes >= 1
        nb = int(rng.integers(1, min(n, 10) + 1))
        return list(1 + rng.multinomial(n - nb, np.ones(nb) / nb))
    raise ValueError(variant)


def cmd_spem(a):
    trace = load_trace(a.group, a.ix)
    ev = Evaluator(trace)
    import shutil
    import tempfile
    d = out_dir(a)
    # private scratch per job (node-local $TMPDIR on a cluster), removed at the end
    work = tempfile.mkdtemp(prefix=f"spem_{a.variant}_", dir=os.environ.get("TMPDIR"))
    tpath = os.path.join(work, "trace.txt")
    np.savetxt(tpath, trace, fmt="%.17g")
    path = os.path.join(d, f"spem_{a.variant}.csv")
    fits, pending = {}, {}
    done = done_starts(path)
    env = {**os.environ, "OMP_NUM_THREADS": "1"}

    def one(s):
        rng = np.random.default_rng(1000 + s)
        orders = spem_orders(a.variant, a.n, rng)
        outp = os.path.join(work, f"{a.variant}_{s:03d}.txt")
        cmd = [SPEM, "-ph", f"-input={tpath}", f"-output={outp}", f"-states={len(orders)}",
               "-orders=" + ",".join(map(str, orders)), f"-maxiter={a.maxiter}"]
        if a.variant == "free":
            cmd += ["-initial=random", f"-seed={s + 1}"]
        rc, so, se, wall, cpu = run_timed(cmd, env=env)
        if rc != 0:
            raise RuntimeError(f"rc={rc} {se[-300:]}")
        its = re.findall(r"Iteration (\d+): diff = \S+, logli = (\S+)", so)
        if not its:                     # e.g. the initial guess has log-likelihood -inf
            m0 = re.search(r"LogLi = (\S+)", so)
            raise RuntimeError(f"no EM iterations (initial LogLi = {m0.group(1) if m0 else '?'})")
        al, A = parse_spem(outp)
        os.remove(outp)
        fits[s] = (al, A)
        row = {"method": "spem", "variant": a.variant, "start": s,
               "own_obj": -float(its[-1][1]), "iter": int(its[-1][0]),
               "converged": int(its[-1][0]) < a.maxiter,
               "cpu_s": cpu, "wall_s": wall, "structure": " ".join(map(str, orders))}
        row.update(ev(al, A))
        return row

    todo = [s for s in range(a.k) if s not in done]
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(one, s): s for s in todo}
        for i, fu in enumerate(as_completed(futs)):
            try:
                row = fu.result()
            except Exception as e:
                row = {"method": "spem", "variant": a.variant, "start": futs[fu],
                       "error": str(e)[-300:]}
            append_row(path, row, "spem")
            if (i + 1) % 25 == 0 or "error" in row:
                print(f"spem {a.variant} {i + 1}/{len(todo)} last own={row.get('own_obj')} "
                      f"err={row.get('error', '')}", flush=True)
            if futs[fu] in fits:
                pending[futs[fu]] = fits.pop(futs[fu])
            if len(pending) >= 25:
                save_fits(d, f"spem_{a.variant}", pending)
                pending.clear()
    save_fits(d, f"spem_{a.variant}", pending)
    shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------
# report: best of K by each selection rule, and expected best-of-k curves
# ----------------------------------------------------------------------------

def expected_best_of_k(sel, val, k):
    """E[value of the start with the lowest `sel` among k drawn without
    replacement from the pool], exact (order statistics over the ranking)."""
    order = np.argsort(sel)
    v = np.asarray(val)[order]
    R = len(v)
    if k > R:
        return np.nan
    from math import comb
    # P(rank i is the best of the k drawn) = C(R-1-i, k-1) / C(R, k)
    w = np.array([comb(R - 1 - i, k - 1) for i in range(R)], dtype=float) / comb(R, k)
    return float(np.sum(w * v))


def cmd_report(a):
    rep, cur = build_report(out_dir(a))
    pd.set_option("display.width", 250)
    cols = ["method", "variant", "starts_ok", "failed", "not_converged", "best_own_paper_W",
            "best_own_paper_TV", "best_own_paper_maxdev", "best_own_emd", "best_own_tv",
            "best_own_common_nll", "best_metric_W", "median_paper_W", "cpu_s_per_start",
            "best_own_structure"]
    print(rep.reindex(columns=cols).to_string(index=False))
    print()
    if len(cur):
        print(cur.pivot_table(index="k", columns=["method", "variant"], values="E_paper_W").to_string())


def build_report(d):
    """Per (method, variant) summary of one results folder; writes report.csv
    and curve_best_of_k.csv there and returns both tables.

    A method whose starts all failed gets a row with starts_ok = 0 (and its
    failure count) instead of making the whole case fail; an empty or
    unreadable CSV (e.g. from a killed job) is skipped with a warning."""
    frames = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".csv") or f == "report.csv" or f.startswith("curve"):
            continue
        try:
            frames.append(pd.read_csv(os.path.join(d, f), on_bad_lines="skip"))
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            print(f"warning: skipping {os.path.join(d, f)}: {e}", file=sys.stderr)
    frames = [x for x in frames if len(x) and "method" in x]
    if not frames:
        raise ValueError(f"no results in {d}")
    df = pd.concat(frames, ignore_index=True)
    if "variant" not in df:
        df["variant"] = ""
    df["variant"] = df["variant"].fillna("")
    if "error" in df:
        bad = df[df["error"].notna()]
        df = df[df["error"].isna()]
    else:
        bad = df.iloc[:0]
    if "own_obj" not in df:
        df["own_obj"] = np.nan
    metrics = ["paper_W", "paper_TV", "paper_maxdev", "emd", "tv", "max_dev", "common_nll"]
    rows, curves = [], []
    keys = pd.concat([df[["method", "variant"]], bad[["method", "variant"]]]).drop_duplicates()
    for m, v in keys.itertuples(index=False):
        g = df[(df.method == m) & (df.variant == v)].dropna(subset=["own_obj"])
        n_failed = int(((bad.method == m) & (bad.variant == v)).sum())
        if g.empty:
            rows.append({"method": m, "variant": v, "starts_ok": 0, "failed": n_failed,
                         "not_converged": 0})
            continue
        bo = g.loc[g.own_obj.idxmin()]
        rows.append({"method": m, "variant": v, "starts_ok": len(g),
                     "failed": n_failed,
                     "not_converged": int((~g["converged"].astype(bool)).sum()) if "converged" in g and g["converged"].notna().any() else 0,
                     **{f"best_own_{k}": bo[k] for k in metrics},
                     "best_own_structure": bo.get("structure", ""),
                     **{f"median_{k}": g[k].median() for k in ("paper_W", "emd", "tv")},
                     "best_metric_W": g.paper_W.min(),
                     "cpu_s_per_start": g.cpu_s.median(), "cpu_s_total": g.cpu_s.sum()})
        for k in (1, 2, 5, 10, 25, 50, 100, 250):
            if k <= len(g):
                curves.append({"method": m, "variant": v, "k": k,
                               **{f"E_{q}": expected_best_of_k(g.own_obj.values, g[q].values, k)
                                  for q in ("paper_W", "paper_TV", "emd", "tv")},
                               "cpu_s": k * g.cpu_s.median()})
    rep = pd.DataFrame(rows)
    cur = pd.DataFrame(curves)
    rep.to_csv(os.path.join(d, "report.csv"), index=False)
    cur.to_csv(os.path.join(d, "curve_best_of_k.csv"), index=False)
    return rep, cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["phfit", "okamura", "spem", "report"])
    ap.add_argument("--group", default="cox_trace")
    ap.add_argument("--ix", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--k", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=NCPU or 4)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--polish_iters", type=int, default=300)
    ap.add_argument("--model", default="ph")
    ap.add_argument("--binned", action="store_true",
                    help="okamura: fit the binned trace (phfit.group) instead of raw samples")
    ap.add_argument("--shape_method", default="increment")
    ap.add_argument("--ubound", type=int, default=None)
    ap.add_argument("--variant", default="paper")
    ap.add_argument("--maxiter", type=int, default=None)
    ap.add_argument("--workers", type=int, default=NCPU or 8)
    ap.add_argument("--results", default=os.path.join(HERE, "results"),
                    help="root folder; each case writes <results>/<group>_<ix>_n<n>/")
    a = ap.parse_args()
    if a.maxiter is None:
        a.maxiter = {"okamura": 5000, "spem": 1000}.get(a.cmd, 0)
    os.makedirs(os.path.join(out_dir(a), "fits"), exist_ok=True)
    {"phfit": cmd_phfit, "okamura": cmd_okamura, "spem": cmd_spem, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
