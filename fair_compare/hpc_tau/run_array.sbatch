#!/bin/bash
# SLURM job script: one array element = one line of $TASKS = one fitting
# case (one method, one trace, one size).  Submitted by submit.sh, which sets
# --array (with a %throttle), --cpus-per-task, --time, --mem, --partition and
# exports TASKS, OFFSET, RESULTS.  Defaults below are overridden by those.
#SBATCH --job-name=phcompare
#SBATCH --mem=8G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.out

set -euo pipefail

# TAU guide: load modules inside the job, after the #SBATCH lines
module purge 2>/dev/null || true
# conda location written by install.sh; else $CONDA_SH; else the usual places
if [ -f "$SLURM_SUBMIT_DIR/conda_path.sh" ]; then source "$SLURM_SUBMIT_DIR/conda_path.sh"; fi
for c in "${CONDA_SH:-}" "$HOME/miniforge3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [ -n "$c" ] && [ -f "$c" ]; then source "$c"; break; fi
done
conda activate phcompare

# one thread per process for BLAS / OpenMP; parallelism comes from the
# workers (EM / SPEM-Fit runs) or torch threads (PhFit), both = cores given
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="${TMPDIR:-/tmp}"

LINE_NO=$((SLURM_ARRAY_TASK_ID + ${OFFSET:-0}))
ARGS=$(sed -n "${LINE_NO}p" "$TASKS")
[ -z "$ARGS" ] && { echo "no line $LINE_NO in $TASKS"; exit 0; }

cd "$SLURM_SUBMIT_DIR/.."           # fair_compare
echo "host $(hostname)  cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)  cores $SLURM_CPUS_PER_TASK"
echo "task $LINE_NO: $ARGS"
# shellcheck disable=SC2086
python fair_compare.py $ARGS --results "$RESULTS"
