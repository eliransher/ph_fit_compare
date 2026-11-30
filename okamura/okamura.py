"""
Python driver for Okamura's PH EM (R package mapfit) via Rscript.

    from okamura import fit_okamura
    res = fit_okamura(model="cf1", n=20, samples=trace)              # trace
    res = fit_okamura(model="ph",  n=20, target_ph=(alpha, T))       # known PH density
    res = fit_okamura(model="herlang", n=50, weighted=(x, w))        # quadrature of any density

Models: 'ph' (general PH) and 'cf1' use the refined EM of Okamura, Dohi &
Trivedi (2011); 'herlang' uses EM with Erlang shape selection.

Returns alpha, T (numpy, PH form; hyper-Erlang is expanded to its PH form),
log-likelihood, iterations, convergence flag, and times:
    times["em_cpu_s"]  user CPU time of the EM itself (reported by mapfit)
    times["em_wall_s"] wall time of the fit inside R
    times["total_wall_s"] including R start-up and file I/O
"""

import csv
import glob
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R_SCRIPT = os.path.join(HERE, "okamura_fit.R")


def find_rscript():
    env = os.environ.get("RSCRIPT")
    if env and os.path.exists(env):
        return env
    exe = shutil.which("Rscript")
    if exe:
        return exe
    cands = sorted(glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe")) + \
        sorted(glob.glob(os.path.expanduser(r"~\AppData\Local\Programs\R\R-*\bin\Rscript.exe")))
    if cands:
        return cands[-1]
    raise FileNotFoundError("Rscript not found; install R or set RSCRIPT")


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def fit_okamura(model, n, samples=None, weighted=None, grouped=None, target_ph=None,
                maxiter=2000, reltol=1.4901161193847656e-08, abstol=float("inf"),
                seed=1, shape_method="increment", lbound=1, ubound=None,
                timeout=None, keep_dir=None):
    """Run one mapfit EM fit.  Give exactly one of
        samples   : 1-d array of observations                (phfit.point)
        weighted  : (x, w) weighted points                    (phfit.point)
        grouped   : (breaks, counts), len(breaks)=len(counts)+1 (phfit.group)
        target_ph : (alpha, T) known PH density                (phfit.density)
    """
    given = [v is not None for v in (samples, weighted, grouped, target_ph)]
    if sum(given) != 1:
        raise ValueError("give exactly one of samples / weighted / grouped / target_ph")
    rscript = find_rscript()
    work = keep_dir or tempfile.mkdtemp(prefix="okamura_")
    os.makedirs(work, exist_ok=True)
    out = os.path.join(work, "fit")

    args = [f"model={model}", f"n={n}", f"out={out}", f"maxiter={maxiter}",
            f"reltol={float(reltol)!r}", "abstol=" + ("Inf" if np.isinf(abstol) else repr(float(abstol))),
            f"seed={seed}", f"shape_method={shape_method}", f"lbound={lbound}",
            f"ubound={'NA' if ubound is None else ubound}"]
    if samples is not None:
        path = os.path.join(work, "data.csv")
        np.savetxt(path, np.asarray(samples, np.float64), fmt="%.17g")
        args += ["mode=point", f"data={path}"]
    elif weighted is not None:
        x, w = (np.asarray(v, np.float64) for v in weighted)
        keep = w > 0
        path = os.path.join(work, "data.csv")
        np.savetxt(path, np.column_stack([x[keep], w[keep]]), fmt="%.17g", delimiter=",")
        args += ["mode=point", f"data={path}"]
    elif grouped is not None:
        breaks, counts = grouped
        rows = [[repr(float(b)) if np.isfinite(b) else "Inf", c] for b, c in
                zip(breaks, list(counts) + ["NA"])]
        path = os.path.join(work, "data.csv")
        _write_csv(path, rows)
        args += ["mode=group", f"data={path}"]
    else:
        a, T = target_ph
        pa, pq = os.path.join(work, "target_alpha.csv"), os.path.join(work, "target_Q.csv")
        np.savetxt(pa, np.asarray(a, np.float64).reshape(1, -1), fmt="%.17g", delimiter=",")
        np.savetxt(pq, np.asarray(T, np.float64), fmt="%.17g", delimiter=",")
        args += ["mode=density_ph", f"target_alpha={pa}", f"target_Q={pq}"]

    t0 = time.perf_counter()
    proc = subprocess.run([rscript, "--vanilla", R_SCRIPT, *args], capture_output=True,
                          text=True, timeout=timeout)
    total_wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"mapfit failed ({model}, n={n}):\n{proc.stderr[-2000:]}")

    alpha = np.loadtxt(out + "_alpha.csv", delimiter=",", ndmin=1)
    T = np.loadtxt(out + "_Q.csv", delimiter=",", ndmin=2)
    with open(out + "_info.csv", newline="") as f:
        info = {r["key"]: r["value"] for r in csv.DictReader(f)}
    if keep_dir is None:
        shutil.rmtree(work, ignore_errors=True)

    def fnum(k):
        try:
            return float(info[k])
        except (KeyError, ValueError, TypeError):
            return float("nan")
    return {"alpha": alpha, "T": T, "model": model, "n": n,
            "llf": fnum("llf"), "kl": fnum("kl"), "iter": int(fnum("iter")),
            "maxiter": maxiter, "converged": info.get("converged") == "TRUE",
            "rerror": fnum("rerror"), "shape": info.get("shape", ""),
            "times": {"em_cpu_s": fnum("cpu_user_s"), "em_wall_s": fnum("wall_s"),
                      "total_wall_s": total_wall}}
