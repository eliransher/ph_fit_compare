"""
PhFit (re-implementation) on the paper's trace dataset: one trace from each of
the five groups in data/, fitted from the 100k samples.

Scores each fit two ways:
  * the paper's metrics (common/metrics.py) against the trace KDE on [0, 5]
    (bandwidth 0.02, as in EM_runs_paper), so numbers line up with Table 1
    and with the SPEM-Fit results in EM_runs_paper/results;
  * corrected metrics against the trace (EMD = int|F-F^|, TV = 1/2 int|f-f^|).

    python run_phfit_dataset.py --n 20 --ix 0 --dist relent
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "common"))
from phfit import Target, fit_phfit, shape_metrics   # noqa: E402
from metrics import DistributionShapeCompareMetrics  # noqa: E402
from trace_utils import PointExtrctorPDFCDF          # noqa: E402

GROUPS = ["cox_trace", "general_trace", "hyper_traces_arr", "mixed_trace",
          "quasi_hyper_traces_arr_fixed"]
DATA = os.path.join(REPO, "data")


def ph_pdf(alpha, T, x):
    a = np.asarray(alpha, float).reshape(1, -1)
    t = -T.sum(axis=1)
    return np.array([float((a @ expm(T * xi) @ t)[0]) for xi in x])


def spem_best(group, ix, n):
    p = os.path.join(REPO, "EM_runs_paper", "results", f"RESULTS__all_results{n}.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    d = d[(d.trace_type == group) & (d.trace_ix == ix)]
    if d.empty:
        return None
    return d.loc[d["Wasserstein"].idxmin()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ix", type=int, default=0)
    ap.add_argument("--dist", default="relent")
    ap.add_argument("--starts", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--out", default=os.path.join(HERE, "results_dataset"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for g in args.groups.split(","):
        with open(os.path.join(DATA, g + ".pkl"), "rb") as f:
            trace = np.asarray(pickle.load(f)[args.ix], float)
        tgt = Target.from_samples(trace)
        t0 = time.perf_counter()
        res = fit_phfit(tgt, args.n, dist=args.dist, n_starts=args.starts,
                        adam_steps=args.steps, seed=args.ix)
        wall = time.perf_counter() - t0
        alpha, T = res["alpha"], res["T"]
        m = shape_metrics(alpha, T, tgt)

        kde = PointExtrctorPDFCDF(trace, minx=0, maxx=5, kde_bandwidth=.02)
        x = kde.x.flatten()
        pm = DistributionShapeCompareMetrics(
            x=x, y_orig=np.clip(np.asarray(kde.pdf).flatten(), 0, None),
            y_fit=np.clip(ph_pdf(alpha, T, x), 0, None)).get_all_metrics()
        pm = pm.iloc[:, 0] if isinstance(pm, pd.DataFrame) else pm

        row = {"group": g, "ix": args.ix, "n": args.n, "dist": args.dist,
               "paper_wasserstein": float(pm["Wasserstein"]),
               "paper_tv_meanabs": float(pm["Total variation (mean abs)"]),
               "paper_maxdev": float(pm["Max deviation"]),
               "emd": m["emd"], "tv": m["tv"], "max_dev": m["max_dev"],
               "fit_mean": m["fit_mean"], "trace_mean": trace.mean(),
               "wall_s": wall,
               **{f"{stage}_{k}": v for stage, d in res["times"].items()
                  for k, v in d.items()}}
        s = spem_best(g, args.ix, args.n)
        if s is not None:
            row.update(spem_best_wasserstein=s["Wasserstein"],
                       spem_best_tv_meanabs=s["Total variation (mean abs)"],
                       spem_best_maxdev=s["Max deviation"])
        rows.append(row)
        np.savez(os.path.join(args.out, f"{g}_{args.ix}_n{args.n}_{args.dist}.npz"),
                 alpha=alpha, T=T)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()},
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"summary_ix{args.ix}_n{args.n}_{args.dist}.csv"),
              index=False)
    cols = ["group", "paper_wasserstein", "spem_best_wasserstein", "paper_tv_meanabs",
            "spem_best_tv_meanabs", "paper_maxdev", "spem_best_maxdev", "emd", "tv", "wall_s"]
    print(df[[c for c in cols if c in df]].to_string(index=False))


if __name__ == "__main__":
    main()
