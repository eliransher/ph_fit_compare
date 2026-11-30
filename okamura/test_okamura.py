"""
Smoke test: Okamura EM (mapfit) on a lognormal trace and a known PH density,
for general PH, CF1 and hyper-Erlang, evaluated with the same metrics as the
PhFit re-implementation (phfit/phfit.py).
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "phfit"))
from okamura import fit_okamura          # noqa: E402
from phfit import Target, shape_metrics  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

rng = np.random.default_rng(1)
trace = rng.lognormal(0, 0.6, 20_000) / np.exp(0.18)
t_trace = Target.from_samples(trace)

z = np.load(os.path.join(HERE, "..", "data", "coxian_example.npz"))   # 168-phase Coxian, mean 1
a, T = z["alpha"], z["T"]
t_ph = Target.from_ph(a, T)

for model in sys.argv[2].split(",") if len(sys.argv) > 2 else ("ph", "cf1", "herlang"):
    for name, tgt, kw in (("lognormal trace", t_trace, {"samples": trace}),
                          ("coxian density", t_ph, {"target_ph": (a, T)})):
        r = fit_okamura(model, N, maxiter=5000, ubound=5, **kw)
        m = shape_metrics(r["alpha"], r["T"], tgt)
        print(f"{model:8s} {name:16s} llf={r['llf']:.5g} iter={r['iter']} conv={r['converged']} "
              f"shape=[{r['shape']}] emd={m['emd']:.4f} tv={m['tv']:.4f} maxdev={m['max_dev']:.3f} "
              f"cpu={r['times']['em_cpu_s']:.1f}s wall={r['times']['total_wall_s']:.1f}s", flush=True)
