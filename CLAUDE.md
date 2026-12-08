# Handoff notes for Claude (read first)

This repository holds the **competitor baselines and the comparison harness**
for the revision of a paper on fitting phase-type (PH) distributions with
gradient descent (GD). The reviewers asked for (1) a comparison with PhFit
(Horváth & Telek 2002), which the paper had left out, and (2) a *fair*
comparison with EM. The paper's own GD method (250 initializations per fit)
is **not** in this repository; it lives in the user's other repository and the
user said "not now" to adding it.

Repository: https://github.com/eliransher/ph_fit_compare (public, branch `main`).

## State of the work (2026-11-30)

Done:
* `phfit/phfit.py`: PhFit re-implementation (body fitting only, **no
  heavy-tail part**): CF1 acyclic PH, distances relent / pdf_area /
  cdf_area, batched multi-start Adam + L-BFGS. Rates are bounded in
  (1e-3/mean, 1/h) so that the fit cannot exploit the evaluation grid.
  `fit_phfit(..., n_polish=None)` polishes all starts in one batch and returns
  every start's result (`all_alpha`, `all_lam`, `all_distance`).
* `okamura/`: Okamura, Dohi & Trivedi EM through the authors' R package
  `mapfit` 1.0.1, called with `Rscript` (`okamura.py` -> `okamura_fit.R`).
  Models `ph` (general), `cf1`, `herlang`; input samples / weighted / grouped
  (binned) / a known PH density. Workaround: `phfit.density` with a PH target
  crashed in `dphase` at huge x, so the R script sets the density to 0 where
  P(X > x) < 1e-15.
* `spemfit/`: G. Horváth's SPEM-Fit (GPL-3, `COPYING.txt` must stay), with
  three bug fixes (`BUILD_NOTES.txt`): `-outformat` parsing, numpy output,
  and a k-means crash on heavy-tailed traces.
* `fair_compare/fair_compare.py`: K starts per method on one trace and size;
  per start it records the method's own objective, a common binned NLL, the
  paper's metrics against the trace KDE, the corrected EMD/TV, CPU/wall time,
  iterations and convergence. `report` builds the best-of-K table and the
  exact expected best-of-k curve (order statistics, no re-running).
* `fair_compare/hpc_tau/`: SLURM kit for the TAU HPC: `../../install.sh`
  (single installer), `make_tasks.py`, `run_array.sbatch`, `submit.sh`
  (throttle to `MAX_RUNNING` jobs in total, default 1000), `collect.sbatch`
  and `collect.py`.
* One finished example: `fair_compare/results/cox_trace_0_n20/` (all methods,
  250 starts; general-PH EM: 25 raw + 250 binned).

**Not done / untested:**
* Nothing has run on Linux or on the cluster yet. Untested pieces: `install.sh`,
  the Linux SPEM-Fit build, the `os.wait4` CPU timing in `run_timed`, the
  SLURM scripts. `submit.sh` was checked only with `DRY_RUN=1`.
* The time limits and memory in `make_tasks.py` (`RES`) are guesses scaled
  from n=20 on a busy workstation. Run one wave (e.g. `ONLY=phfit_n20`), read
  `sacct ... Elapsed,TotalCPU,MaxRSS`, and adjust before the full run.
* TAU's partition name, maximum wall time and per-user job limit are unknown.
  The user finds the partition with `check_my_partitions`. Some `okamura_ph`
  limits are 72 h, which may be above TAU's maximum; tasks resume when
  resubmitted.

## The experiment

* Data: `data/*.pkl`, five groups, 262 traces of 100 000 samples (mean 1):
  cox 50, general 50, hyper 50, mixed 62, quasi-hyper 50.
* Per trace and per size n = 20, 50, 70 (786 cases):
  PhFit (250 starts), SPEM-Fit `paper` setup (250), SPEM-Fit `free` setup
  (250), mapfit CF1 (1 run; it is deterministic, with an internal grid of
  starts). General-PH mapfit EM only on a subset (`--okamura_ph`: traces 0-9
  of each group, n = 20 and 50, 25 starts), because one fit costs about 35 CPU-min
  at n=20 and does not converge within 5000 iterations.
* SPEM-Fit `paper` reproduces the original manuscript's EM baseline: random
  branch orders, 5 branches (10 for n >= 50) of size >= 2 (so f(0) = 0),
  k-means start (deterministic), 1000 iterations. `free` allows 1-10 branches
  of size >= 1 with random starts. In the original manuscript this baseline
  was attributed to Okamura et al., but it was SPEM-Fit; the revision should
  name each method correctly.

## Rules the user cares about

* **Selection is by each method's own objective** (likelihood, or the PhFit
  distance) using only the data, never by the evaluation metric. Report best
  of K at equal K, the best-of-k curve, and equal-CPU-time comparisons.
* **Record and report runtimes** (CPU and wall) for every stage of every
  method, including competitors. Compare by CPU time; give every method the
  same cores. Wall time depends on parallelism: say which you report.
* Binned (grouped) EM runs are only an internal speed check. They agreed with
  raw-sample runs on the example (best W 0.00287 against 0.00289). Numbers
  that go into the paper come from raw-sample runs, and any number that does
  come from binned runs has to be stated as such.
* Metric caveat: `paper_TV` (`common/metrics.py`, "Total variation (mean
  abs)") is the mean |f - f^| over the grid, not the total variation; it can
  exceed 1. Use `tv` = ½∫|f - f^| and `emd` = ∫|F - F^| for the revision.
  The paper metrics compare with a KDE (bandwidth 0.02) on [0, 5] only.
* Don't commit or push unless the user asks. They have asked for everything to be pushed to
  this repository so far.

## Results so far (cox_trace #0, n = 20, best by own objective)

| method | starts | W vs KDE | TV(paper) | CPU / start |
|---|---|---|---|---|
| mapfit CF1 | 1 | 0.00118 | 0.0028 | 21 s |
| mapfit general PH, raw | 25 | 0.00289 (median 0.035, 0/25 converged) | 0.0035 | 2126 s |
| PhFit | 250 | 0.00156 | 0.0029 | 1.3 s (batch share) |
| SPEM-Fit free | 250 | 0.00113 | 0.0028 | 9.3 s |
| SPEM-Fit paper | 250 | 0.00154 | 0.0032 | 9.2 s |

These were timed on a workstation shared with other jobs, so the CPU times
are only indicative. The likelihood-best PhFit start is worse in W than its
expected best of 50, because with 100k samples the binned likelihood fits
histogram noise.

## Next steps

1. On TAU: run `install.sh`; it should end with `INSTALL OK`. Then submit one
   test job (`fair_compare/hpc_tau/README.md`), then `ONLY=phfit_n20`, then
   everything.
2. Tune `RES` in `make_tasks.py` from `sacct`. Raise the throttles of the
   long arrays when the short ones finish (`scontrol update
   ArrayTaskThrottle=`).
3. `collect.py` writes `summary.csv`, `all_reports.csv` and `all_curves.csv`
   into the results folder.
   `fair_compare/compare_gd.py` sets the baselines beside the GD numbers of the
   manuscript (its Tables 1-2, built into the script). GD was scored against a
   KDE with bandwidth **0.05** (`shape/challenge/run_PH_fit.py`), not 0.02 as
   the `paper_*` columns here. The script re-scores each method's
   own-objective winner from `fits/*.npz` against the 0.05 KDE (default
   `--bw 0.05`) and averages the same way as the paper (mean EMD, TV, max
   deviation over traces; fraction of traces with EMD < 0.01, a failed trace
   counting as not below). Run it where the fits are (TAU):
   `python compare_gd.py --results <results>` writes
   `compare_gd_bw0.05.csv` and `rescored_bw0.05.csv`.
4. Not yet requested, but already discussed with the user:
   * add the user's GD method as a fourth task type (same cores and the same metrics);
   * run a CF1-restricted GD ablation;
   * add mapfit `herlang` as Okamura's hyper-Erlang counterpart to SPEM-Fit;
   * run the Bobbio–Telek benchmark;
   * add the PhFit heavy-tail part for the heavy-tailed `general_trace` group;
   * extend the mapfit driver to MAPs (`mapfit.point` with `map(n)` / `erhmm(n)`) for the user's MAP work.

## Pitfalls already met

* GPU float64 is slow on consumer and workstation cards, so run PhFit on CPU.
* If PhFit's rates are unbounded, the optimizer games the grid (rates around 1e15
  and a negative relative entropy); keep `lam_max = 1/h`.
* For the heavy-tailed `general_trace` (SCV around 35), the grid reaches x around 150, so
  h is coarse near 0 and the rates are capped. PhFit fits there are poor; consider a
  finer grid or the heavy-tail part.
* mapfit `herlang` with `shape_method="increment"` can stop with fewer than n
  phases. Report the phases actually used, or use `"all"` at small n.
* mapfit passes extra arguments to the density function (`f(x, ...)`).
* SPEM-Fit: set `OMP_NUM_THREADS=1` and run one process per core. Its
  `-states` with `-orders` given still yields sum(orders) phases.
* Windows only: the timing uses `GetProcessTimes`; R lives at
  `C:\Program Files\R\R-*`.
