# ph_fit_compare

Baselines and an equal-starts comparison for fitting phase-type (PH)
distributions to traces:

| Method | Folder | What it is |
|---|---|---|
| **PhFit** | `phfit/` | Re-implementation of the body fitting of Horváth & Telek, *PhFit: A general phase-type fitting tool* (TOOLS 2002): CF1 acyclic PH, relative-entropy / PDF-area / CDF-area distances, batched multi-start Adam + L-BFGS. The heavy-tail part of PhFit is not included. |
| **Okamura EM** | `okamura/` | Python driver for the authors' R package [`mapfit`](https://cran.r-project.org/package=mapfit) (Okamura, Dohi & Trivedi 2011): general PH, CF1 and hyper-Erlang EM, from samples, binned data or a known density. |
| **SPEM-Fit** | `spemfit/` | G. Horváth's SPEM-Fit (2013, GPL-3, see `spemfit/COPYING.txt`), hyper-Erlang EM for PH/MAP, with three bug fixes (see `spemfit/BUILD_NOTES.txt`). |
| **Comparison** | `fair_compare/` | Runs every method with the same number of starts on the same trace, picks each method's winner by its own objective, and scores all fits with the same metrics and CPU time. `fair_compare/hpc_tau/` runs it as SLURM job arrays on the TAU HPC. |

Shared helpers are in `common/` (`metrics.py`: shape metrics on a grid;
`trace_utils.py`: trace KDE).

## Data

`data/` holds the traces: five groups, 262 traces of 100 000 samples each,
all with mean 1.

| File | Traces |
|---|---|
| `cox_trace.pkl` | 50 |
| `general_trace.pkl` | 50 |
| `hyper_traces_arr.pkl` | 50 |
| `mixed_trace.pkl` | 62 |
| `quasi_hyper_traces_arr_fixed.pkl` | 50 |

Each file is a pickled NumPy array of shape `(traces, 100000)`.
`coxian_example.npz` is a 168-phase Coxian (`alpha`, `T`) used by the demos.

## Requirements

* Python 3.10+ with numpy, scipy, pandas, scikit-learn, PyTorch (CPU is enough)
* R 4.x with `mapfit` (`install.packages("mapfit")`; needs a C++ compiler)
* g++ with OpenMP, to build SPEM-Fit:
  `bash fair_compare/hpc_tau/build_spemfit.sh` -> `spemfit/build_linux/spemfit`
  (or set `SPEMFIT=/path/to/spemfit`)

`install.sh` installs all of it into a conda environment in one go:

```bash
curl -fsSL https://raw.githubusercontent.com/eliransher/ph_fit_compare/main/install.sh | bash
```

Running on the TAU HPC: `fair_compare/hpc_tau/README.md`. Picking up the
work (for a new Claude session): `CLAUDE.md`.

## Quick start

```bash
cd fair_compare
python fair_compare.py phfit   --group cox_trace --ix 0 --n 20 --k 250
python fair_compare.py spem    --group cox_trace --ix 0 --n 20 --k 250 --variant paper
python fair_compare.py spem    --group cox_trace --ix 0 --n 20 --k 250 --variant free
python fair_compare.py okamura --group cox_trace --ix 0 --n 20 --k 1 --model cf1
python fair_compare.py okamura --group cox_trace --ix 0 --n 20 --k 25 --model ph
python fair_compare.py report  --group cox_trace --ix 0 --n 20
```

Results go to `fair_compare/results/<group>_<ix>_n<n>/`: one CSV per method
with every start, `report.csv` (best by each method's own objective) and
`curve_best_of_k.csv` (expected best of k starts, k = 1...250).
`fair_compare/results/cox_trace_0_n20/` contains a finished example.

### Metrics

* `paper_W`, `paper_TV`, `paper_maxdev`: Wasserstein, mean |f - f^| and
  max |f - f^| against the trace KDE on [0, 5] (`common/metrics.py`).
  `paper_TV` is the mean over the grid, not the total variation.
* `emd` = ∫|F - F^| dx and `tv` = ½∫|f - f^| dx against the trace's empirical
  CDF and histogram.
* `common_nll`: the binned negative log-likelihood of the trace, computed the
  same way for every method.
* `cpu_s`, `wall_s`: per start (PhFit: its share of the batch).
