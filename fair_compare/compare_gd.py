"""
Compare the EM / PhFit baselines of this repository with the GD results that
the paper reports (Tables 1 and 2 of the submitted manuscript).

    python compare_gd.py [--results results] [--bw 0.05] [--out compare_gd.csv]

What is compared
  The paper's GD numbers are averages over traces of the shape metrics in
  common/metrics.py (EMD = "Wasserstein", TV = mean |f - f^|, max deviation),
  measured against a KDE of the trace on [0, 5] (500 points) with
  bandwidth 0.05 (shape/challenge/run_PH_fit.py), and the fraction of traces
  with EMD < 0.01.  The best GD replica was chosen by GD's own loss.

  For each case (trace x size) and method, this script takes the start that is
  best by the method's OWN objective, re-scores that fit against the same KDE
  as GD (default bandwidth 0.05; fair_compare.py's paper_* columns use 0.02),
  and averages the same way.  A method with no successful start on a trace
  counts as "not below 0.01" in the fraction and is left out of the means
  (cases_ok says on how many traces it succeeded).

Needs the per-start CSVs and fits/*.npz of the run (i.e. run it on TAU, where
the results are).  With --bw 0.02 the fits are not needed: the paper_* columns
of the CSVs are used directly.
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "common"))
sys.path.insert(0, os.path.join(REPO, "phfit"))
DATA = os.path.join(REPO, "data")

# group in this repository -> dataset name in the paper
PAPER_NAME = {"cox_trace": "Coxian", "general_trace": "General", "hyper_traces_arr": "HE",
              "mixed_trace": "Mixed", "quasi_hyper_traces_arr_fixed": "MHE"}

N_TRACES = {"cox_trace": 50, "general_trace": 50, "hyper_traces_arr": 50, "mixed_trace": 62,
            "quasi_hyper_traces_arr_fixed": 50}

# GD, from the submitted manuscript: Table 1 (max deviation, TV) and Table 2
# (EMD, fraction of traces with EMD < 0.01), per initialisation family.
INITS = ["Coxian", "General", "HE", "MHE", "Mixed"]
_T1 = """
Coxian 20 0.012 0.059 0.013 0.013 0.020 | 0.002 0.002 0.002 0.002 0.002
Coxian 50 0.012 0.122 0.060 0.192 0.035 | 0.002 0.002 0.002 0.003 0.002
Coxian 70 0.012 0.152 0.083 0.252 0.054 | 0.002 0.002 0.003 0.004 0.002
General 20 0.085 0.022 0.039 0.012 0.017 | 0.004 0.002 0.002 0.001 0.002
General 50 0.083 0.043 0.022 0.026 0.018 | 0.004 0.002 0.002 0.001 0.001
General 70 0.090 0.023 0.019 0.032 0.016 | 0.004 0.002 0.001 0.001 0.001
HE 20 0.745 0.824 0.713 0.710 0.715 | 0.060 0.066 0.058 0.058 0.058
HE 50 0.575 0.601 0.314 0.327 0.297 | 0.043 0.041 0.018 0.019 0.019
HE 70 0.568 0.548 0.121 0.174 0.147 | 0.042 0.034 0.006 0.007 0.007
Mixed 20 0.020 0.090 0.020 0.026 0.022 | 0.002 0.003 0.002 0.002 0.002
Mixed 50 0.017 0.117 0.034 0.121 0.037 | 0.002 0.002 0.002 0.002 0.002
Mixed 70 0.016 0.126 0.069 0.142 0.061 | 0.002 0.002 0.003 0.003 0.002
MHE 20 0.048 0.138 0.070 0.062 0.053 | 0.008 0.010 0.008 0.008 0.008
MHE 50 0.036 0.153 0.032 0.041 0.030 | 0.004 0.006 0.003 0.002 0.002
MHE 70 0.036 0.259 0.057 0.058 0.038 | 0.004 0.006 0.002 0.002 0.002
"""
_T2 = """
Coxian 20 0.002 0.003 0.002 0.002 0.002 | 1.00 0.96 1.00 1.00 1.00
Coxian 50 0.002 0.004 0.002 0.005 0.002 | 1.00 0.92 1.00 0.78 1.00
Coxian 70 0.002 0.004 0.003 0.006 0.003 | 1.00 0.90 0.96 0.78 0.96
General 20 0.003 0.006 0.004 0.001 0.003 | 1.00 0.90 0.98 1.00 1.00
General 50 0.003 0.006 0.003 0.002 0.002 | 0.96 0.90 1.00 1.00 1.00
General 70 0.003 0.007 0.003 0.002 0.002 | 1.00 0.80 1.00 1.00 1.00
HE 20 0.053 0.074 0.062 0.063 0.056 | 0.22 0.22 0.24 0.26 0.28
HE 50 0.033 0.042 0.012 0.012 0.012 | 0.46 0.32 0.62 0.54 0.60
HE 70 0.033 0.032 0.004 0.005 0.005 | 0.46 0.38 0.98 0.90 0.96
Mixed 20 0.003 0.005 0.003 0.003 0.002 | 0.95 0.92 0.94 0.95 0.97
Mixed 50 0.002 0.004 0.002 0.004 0.002 | 1.00 0.97 1.00 0.84 1.00
Mixed 70 0.002 0.004 0.003 0.004 0.003 | 1.00 0.94 0.97 0.87 0.97
MHE 20 0.014 0.022 0.014 0.016 0.014 | 0.56 0.34 0.54 0.54 0.52
MHE 50 0.007 0.015 0.003 0.004 0.003 | 0.74 0.52 0.94 0.92 0.96
MHE 70 0.006 0.014 0.002 0.003 0.002 | 0.76 0.46 0.98 0.96 1.00
"""


def gd_table():
    rows = []
    for tab, (m1, m2) in ((_T1, ("maxdev", "tv")), (_T2, ("emd", "below"))):
        for line in tab.strip().splitlines():
            left, right = line.split("|")
            ds, n, *a = left.split()
            b = right.split()
            for init, x, y in zip(INITS, a, b):
                rows.append({"dataset": ds, "n": int(n), "init": init, m1: float(x), m2: float(y)})
    g = pd.DataFrame(rows).groupby(["dataset", "n", "init"]).first().reset_index()
    return g


# ----------------------------------------------------------------------------
# re-scoring the own-objective winners against the KDE that GD was scored on
# ----------------------------------------------------------------------------

_TRACES = {}


def trace(group, ix):
    if group not in _TRACES:
        with open(os.path.join(DATA, group + ".pkl"), "rb") as f:
            _TRACES.clear()                      # one group in memory at a time
            _TRACES[group] = pickle.load(f)
    return np.asarray(_TRACES[group][ix], np.float64)


def load_fit(case_dir, csv_name, start):
    """(alpha, T) of one start, from either fits layout."""
    import phfit as P
    fits = os.path.join(case_dir, "fits")
    name = {"phfit": "phfit_cf1_relent"}.get(csv_name, csv_name)
    one = os.path.join(fits, f"{name}.npz")
    if os.path.exists(one):
        z = np.load(one)
        if f"alpha_{start:03d}" in z:
            return z[f"alpha_{start:03d}"], z[f"T_{start:03d}"]
        if "lam" in z:                                   # PhFit: all starts in CF1 form
            return P.cf1_matrices(z["alpha"][start], z["lam"][start])
    old = os.path.join(fits, f"{csv_name}_{start:03d}.npz")   # older one-file-per-start layout
    if os.path.exists(old):
        z = np.load(old)
        return z["alpha"], z["T"]
    return None


def rescore(results, bw):
    import torch
    from metrics import DistributionShapeCompareMetrics
    from trace_utils import PointExtrctorPDFCDF
    from phfit import ph_grid

    rows, kde_key, kde = [], None, None
    cases = sorted(d for d in os.listdir(results) if re.fullmatch(r"(.+)_(\d+)_n(\d+)", d))
    cases.sort(key=lambda d: re.fullmatch(r"(.+)_(\d+)_n(\d+)", d).groups()[:2])
    for i, name in enumerate(cases):
        group, ix, n = re.fullmatch(r"(.+)_(\d+)_n(\d+)", name).groups()
        ix, n = int(ix), int(n)
        d = os.path.join(results, name)
        for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
            csv_name = os.path.basename(f)[:-4]
            if csv_name in ("report", "curve_best_of_k"):
                continue
            try:
                df = pd.read_csv(f, on_bad_lines="skip")
            except Exception:
                continue
            if df.empty or "own_obj" not in df:
                continue
            ok = df[df["error"].isna()] if "error" in df else df
            ok = ok.dropna(subset=["own_obj"])
            row = {"group": group, "ix": ix, "n": n, "method": df.method.iloc[0],
                   "variant": str(df.variant.iloc[0]), "starts_ok": len(ok)}
            if len(ok):
                best = ok.loc[ok.own_obj.idxmin()]
                fit = load_fit(d, csv_name, int(best.start))
                row["start"] = int(best.start)
                if fit is not None:
                    if kde_key != (group, ix):
                        kde_key = (group, ix)
                        kde = PointExtrctorPDFCDF(trace(group, ix), minx=0, maxx=5, kde_bandwidth=bw)
                    x = kde.x
                    al, T = (np.asarray(v, np.float64) for v in fit)
                    with torch.no_grad():
                        fk, _ = ph_grid(torch.tensor(al)[None], torch.tensor(T)[None], x[1] - x[0], len(x))
                    scm = DistributionShapeCompareMetrics(x=x, y_orig=kde.pdf,
                                                          y_fit=np.clip(fk[0].numpy(), 0, None))
                    row.update(emd=float(scm.earth_movers_distance()), tv=float(scm.total_variation()),
                               maxdev=float(scm.max_deviation()))
                else:
                    row["missing_fit"] = True
            rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"rescored {i + 1}/{len(cases)} cases", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def from_reports(results):
    """bw 0.02: take the paper_* columns of the own-objective winners from all_reports.csv."""
    r = pd.read_csv(os.path.join(results, "all_reports.csv"))
    r = r.rename(columns={"best_own_paper_W": "emd", "best_own_paper_TV": "tv",
                          "best_own_paper_maxdev": "maxdev"})
    r["variant"] = r["variant"].fillna("").astype(str)
    return r[["group", "ix", "n", "method", "variant", "starts_ok", "emd", "tv", "maxdev"]]


def aggregate(per_case):
    rows = []
    for (g, n, m, v), x in per_case.groupby(["group", "n", "method", "variant"]):
        good = x.dropna(subset=["emd"])
        N = N_TRACES.get(g, x.ix.nunique())
        rows.append({"dataset": PAPER_NAME.get(g, g), "n": n, "method": f"{m}:{v}",
                     "traces": N, "cases_ok": len(good),
                     "emd": good.emd.mean(), "emd_median": good.emd.median(),
                     "below": (good.emd < 0.01).sum() / N,
                     "tv": good.tv.mean(), "maxdev": good.maxdev.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--bw", type=float, default=0.05, help="KDE bandwidth of the reference (GD: 0.05)")
    ap.add_argument("--out", default=None, help="output CSV (default <results>/compare_gd_bw<bw>.csv)")
    a = ap.parse_args()
    if abs(a.bw - 0.02) < 1e-12 and os.path.exists(os.path.join(a.results, "all_reports.csv")):
        per_case = from_reports(a.results)
    else:
        per_case = rescore(a.results, a.bw)
        per_case.to_csv(os.path.join(a.results, f"rescored_bw{a.bw:g}.csv"), index=False)
    agg = aggregate(per_case)

    gd = gd_table()
    gd_best = gd.groupby(["dataset", "n"]).agg(emd=("emd", "min"), below=("below", "max"),
                                               tv=("tv", "min"), maxdev=("maxdev", "min")).reset_index()
    gd_best["method"] = "GD:best init (paper)"
    gd_mixed = gd[gd.init == "Mixed"].drop(columns="init").assign(method="GD:Mixed init (paper)")
    both = pd.concat([agg, gd_best, gd_mixed], ignore_index=True)
    order = {k: i for i, k in enumerate(PAPER_NAME.values())}
    both = both.sort_values(["dataset", "n", "method"], key=lambda s: s.map(order) if s.name == "dataset" else s)
    out = a.out or os.path.join(a.results, f"compare_gd_bw{a.bw:g}.csv")
    both.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    cols = ["dataset", "n", "method", "cases_ok", "emd", "below", "tv", "maxdev", "emd_median"]
    print(both.reindex(columns=cols).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
