#!/bin/bash
# SLURM job script: merge all finished cases into results/all_reports.csv,
# all_curves.csv and summary.csv.  submit.sh queues it to start after every
# fitting array has ended (afterany), so it also runs when some tasks failed.
#SBATCH --job-name=pc_collect
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail
module purge 2>/dev/null || true
# conda location written by install.sh; else $CONDA_SH; else the usual places
if [ -f "$SLURM_SUBMIT_DIR/conda_path.sh" ]; then source "$SLURM_SUBMIT_DIR/conda_path.sh"; fi
for c in "${CONDA_SH:-}" "$HOME/miniforge3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [ -n "$c" ] && [ -f "$c" ]; then source "$c"; break; fi
done
conda activate phcompare
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
python collect.py --results "$RESULTS"
