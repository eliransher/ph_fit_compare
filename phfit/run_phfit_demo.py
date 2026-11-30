"""
Smoke test for phfit.py on a few targets of different kinds.

    python run_phfit_demo.py [--n 20] [--starts 64] [--steps 1500]
"""
import argparse
import os
import pickle
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phfit import DISTANCES, Target, fit_phfit, shape_metrics  # noqa: E402

# a 168-phase Coxian with mean 1 from the paper's PH dataset
COX_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "coxian_example.npz")


def scaled(dist):
    """Scale a frozen scipy distribution to mean 1 (as in the paper)."""
    m = dist.mean()
    return (lambda x: dist.pdf(x * m) * m), (lambda x: dist.cdf(x * m))


def targets():
    out = {}
    z = np.load(COX_NPZ)
    a, T = z["alpha"], z["T"]
    out["coxian_ph"] = Target.from_ph(a, T)

    pdf, cdf = scaled(stats.lognorm(s=0.6))
    out["lognormal"] = Target.from_callables(pdf, cdf, 1.0, x_max=6.0)

    g1, g2 = stats.gamma(a=30, scale=0.4 / 30), stats.gamma(a=40, scale=1.6 / 40)
    out["bimodal_gamma"] = Target.from_callables(lambda x: .5 * g1.pdf(x) + .5 * g2.pdf(x),
                                                 lambda x: .5 * g1.cdf(x) + .5 * g2.cdf(x),
                                                 1.0, x_max=3.0)

    pdf, cdf = scaled(stats.weibull_min(c=0.7))
    out["weibull_c0.7"] = Target.from_callables(pdf, cdf, 1.0, x_max=12.0)

    rng = np.random.default_rng(1)
    out["trace_lognormal"] = Target.from_samples(rng.lognormal(0, 0.6, 50_000) / np.exp(0.18))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--starts", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rows = []
    for name, tgt in targets().items():
        dists = ("relent",) if tgt.kind == "trace" else DISTANCES
        for dist in dists:
            res = fit_phfit(tgt, args.n, dist=dist, n_starts=args.starts,
                            adam_steps=args.steps, device=args.device)
            m = shape_metrics(res["alpha"], res["T"], tgt)
            t = res["times"]
            rows.append((name, dist, res["distance"], m["emd"], m["tv"], m["max_dev"],
                         m["fit_mean"], t["total"]["wall_s"], t["total"]["cpu_s"]))
            print("{:16s} {:9s} obj={:.4g} emd={:.4f} tv={:.4f} maxdev={:.4f} "
                  "mean={:.4f} wall={:.1f}s cpu={:.1f}s".format(*rows[-1]), flush=True)


if __name__ == "__main__":
    main()
