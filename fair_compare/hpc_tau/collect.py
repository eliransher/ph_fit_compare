"""
Merge all finished cases into tables.

    python collect.py [--results ../results]

Writes into the results folder
  all_reports.csv  one row per case x method/variant (best by the method's own
                   objective, medians, CPU time, convergence counts)
  all_curves.csv   expected best-of-k for every case x method/variant
  summary.csv      per group x n x method/variant: median over traces, the
                   share of traces on which the method has the lowest EMD, and
                   cases_ok (traces with at least one successful start),
                   starts_ok, failed and not_converged counts

A method whose starts all failed in a case appears with starts_ok = 0 (its
metrics empty); the case is kept for the other methods.
"""
import argparse
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from fair_compare import build_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    reps, curs = [], []
    for name in sorted(os.listdir(a.results)):
        m = re.fullmatch(r"(.+)_(\d+)_n(\d+)", name)
        d = os.path.join(a.results, name)
        if not m or not os.path.isdir(d):
            continue
        try:
            rep, cur = build_report(d)
        except ValueError as e:       # nothing finished yet in this case
            print(f"warning: no results in {name}: {e}", file=sys.stderr)
            continue
        except Exception as e:        # keep going; report the broken case
            print(f"warning: skipping {name}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        for t in (rep, cur):
            t.insert(0, "n", int(m.group(3)))
            t.insert(0, "ix", int(m.group(2)))
            t.insert(0, "group", m.group(1))
        reps.append(rep)
        curs.append(cur)
    if not reps:
        print("no finished cases")
        return
    rep = pd.concat(reps, ignore_index=True)
    cur = pd.concat(curs, ignore_index=True)
    rep["label"] = rep.method + ":" + rep.variant
    rep["wins_emd"] = rep.groupby(["group", "ix", "n"]).best_own_emd.transform("min") == rep.best_own_emd
    summ = rep.groupby(["group", "n", "label"]).agg(
        cases=("ix", "count"),
        cases_ok=("starts_ok", lambda x: int((x > 0).sum())),
        starts_ok=("starts_ok", "sum"),
        median_W=("best_own_paper_W", "median"),
        median_emd=("best_own_emd", "median"),
        median_tv=("best_own_tv", "median"),
        median_maxdev=("best_own_max_dev", "median"),
        share_best_emd=("wins_emd", "mean"),
        median_cpu_s_per_start=("cpu_s_per_start", "median"),
        not_converged=("not_converged", "sum"),
        failed=("failed", "sum")).reset_index()
    rep.to_csv(os.path.join(a.results, "all_reports.csv"), index=False)
    cur.to_csv(os.path.join(a.results, "all_curves.csv"), index=False)
    summ.to_csv(os.path.join(a.results, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
