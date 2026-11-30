# Running the shape-fitting comparison on the TAU HPC

Equal-starts comparison of **PhFit** (re-implementation, `phfit/`),
**Okamura EM** (authors' R package `mapfit`, `okamura/`) and
**SPEM-Fit** (Horváth's C++ code, `spemfit/`) on the trace dataset in
`data/` (5 groups, 262 traces of 100k samples), at PH sizes
20, 50 and 70. Driver: `fair_compare/fair_compare.py`.

## What is needed

| Software | Where it comes from |
|---|---|
| Python 3.12, numpy, scipy, pandas, scikit-learn | conda env `phcompare` (`environment.yml`) |
| PyTorch (CPU build) | pip, inside the env |
| R 4.4 + Rcpp, Matrix, R6 | conda-forge, inside the env |
| `mapfit`, `deformula` (R) | CRAN, installed by `install.sh` |
| g++ with OpenMP | conda `compilers` (or `module load gcc/gcc-12.1.0`) |
| SPEM-Fit | built from `spemfit/*.cpp` by `build_spemfit.sh` |
| SLURM | the TAU cluster |

The datasets are in the repository (`data/*.pkl`, ~210 MB).

## TAU access

* You need membership in the "power" group and your TAU username; from off
  campus connect the GlobalProtect VPN first.
* `ssh <user>@slurmlogin.tau.ac.il`
* `check_my_partitions` lists the partitions you may submit to (if it shows
  nothing, write to hpc@tauex.tau.ac.il).

## One-time setup (login node)

One command installs everything (repository, conda env with Python + R +
compilers, mapfit, SPEM-Fit) and tests every method; it ends with `INSTALL OK`:

```bash
curl -fsSL https://raw.githubusercontent.com/eliransher/ph_fit_compare/main/install.sh | bash
```

or, inside a clone, `bash install.sh`. It uses an existing conda if there is
one, else installs Miniforge into `~/miniforge3`, and logs to
`~/ph_fit_compare_install.log`. It is safe to run again. The job scripts find
conda through `hpc_tau/conda_path.sh`, which the installer writes.

## Running

```bash
cd fair_compare/hpc_tau
python make_tasks.py                    # cheap methods, all traces, n=20,50,70
python make_tasks.py --okamura_ph       # + Okamura general-PH EM on traces 0-9, n=20,50
PARTITION=<partition> bash submit.sh    # submits every task file as job arrays
PARTITION=<partition> ONLY=phfit_n20 bash submit.sh   # or one file at a time
DRY_RUN=1 PARTITION=<partition> bash submit.sh        # print the sbatch calls only
```

### How the jobs are organised

* `run_array.sbatch` is the SLURM job script. One array element runs one
  line of a task file, i.e. one method on one trace at one size, on
  `--cpus-per-task` cores (the 250 starts run in parallel inside the job).
* `submit.sh` submits one job array per task file (method x size: 14 arrays,
  3 244 tasks with `--okamura_ph`), with the cores / time / memory from
  `make_tasks.py`.
* **Concurrency:** `MAX_RUNNING` (default 1000) caps the number of running
  jobs over all arrays. Each array gets a `%throttle` proportional to its
  size (80 for a 262-task array), so the throttles add up to at most 1000.
  When the short arrays (e.g. `okamura_cf1_*`) finish, give their share to
  the long ones: `scontrol update JobId=<array job id> ArrayTaskThrottle=<n>`.
  The cluster's own per-user limits apply on top.
* Arrays longer than `MAX_ARRAY` (default 1000, SLURM's usual
  `MaxArraySize`) are split automatically.
* `collect.sbatch` is queued with `--dependency=afterany:<all arrays>`, so
  the summary tables are built once everything has ended, also if some tasks
  failed or hit the time limit.
* Monitor with `squeue -u $USER`; per-task logs are in `hpc_tau/logs/`;
  `sacct -j <jobid> --format=JobID,State,Elapsed,TotalCPU,MaxRSS` gives the
  real run times and memory for tuning `RES` in `make_tasks.py`.

Try a single file first (e.g. `ONLY=phfit_n20`), check the elapsed times with
`sacct -j <jobid> --format=JobID,Elapsed,TotalCPU,State`, and adjust the time
limits in `make_tasks.py` (`RES`) before the large waves.

Tasks are resumable: a case that was killed (time limit) continues from the
starts already written to its CSV when the same task is submitted again.

| Task file | What | Starts per case |
|---|---|---|
| `phfit_n*` | PhFit, CF1, relative entropy (binned likelihood), batched Adam + L-BFGS | 250 |
| `spem_paper_n*` | SPEM-Fit as in `EM_runs_paper`: random branch orders, 5 (n=20) or 10 branches of size >= 2, k-means start, 1000 iterations | 250 |
| `spem_free_n*` | SPEM-Fit, 1-10 branches of size >= 1, random start | 250 |
| `okamura_cf1_n*` | mapfit CF1 EM; deterministic (internal grid of starts) | 1 |
| `okamura_ph_n*` | mapfit general-PH EM, random dense starts, raw samples, 5000 iterations | 25 |

Selection is always by the method's own objective (likelihood / PhFit
distance), never by the evaluation metric.

## Results

Each case writes `fair_compare/results/<group>_<ix>_n<n>/`:
one CSV per method with every start (own objective, common binned NLL, paper
metrics vs the trace KDE, corrected EMD/TV, CPU and wall time, iterations,
convergence), `fits/*.npz` with the fitted parameters, and `report.csv` /
`curve_best_of_k.csv`.

```bash
python collect.py        # -> results/all_reports.csv, all_curves.csv, summary.csv
```

## Timing

Each job gets a fixed number of cores (`--cpus-per-task` from `RES`), BLAS and
OpenMP are pinned to 1 thread, and parallel runs use exactly that many
workers. CPU time is recorded per run (SPEM-Fit: the child process'
user+system time; mapfit: R's own timer; PhFit: the batch's process time
divided by the number of starts), so compare methods by CPU time. The job log
records the node's CPU model. Run your own GD method with the same core count
on the same partition.
