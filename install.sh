#!/bin/bash
# Install everything needed to run the PH fitting comparison on Linux (TAU HPC).
#
# One command on the login node:
#   curl -fsSL https://raw.githubusercontent.com/eliransher/ph_fit_compare/main/install.sh | bash
# or, inside an existing clone:
#   bash install.sh
#
# What it does (safe to run again; finished steps are skipped):
#   1. clones the repository to ~/ph_fit_compare (if not run inside a clone)
#   2. conda: uses an existing conda, else installs Miniforge into ~/miniforge3
#   3. creates the conda env "phcompare": Python 3.12, numpy, scipy, pandas,
#      scikit-learn, PyTorch (CPU), R 4.4, C/C++ compilers
#   4. installs the R packages deformula + mapfit (Okamura's EM) from CRAN
#   5. builds SPEM-Fit -> spemfit/build_linux/spemfit
#   6. checks every package and runs a short test of every method
# Needs internet access (GitHub, conda-forge, CRAN, download.pytorch.org).
# Log: ~/ph_fit_compare_install.log
set -euo pipefail

REPO_URL="https://github.com/eliransher/ph_fit_compare.git"
ENV_NAME="phcompare"
LOG="$HOME/ph_fit_compare_install.log"
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "=== $* ==="; }
trap 'echo; echo "INSTALL FAILED (line $LINENO). See $LOG"' ERR

# --- 1. repository ----------------------------------------------------------
step "1/6 repository"
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
if [ -n "$SELF_DIR" ] && [ -f "$SELF_DIR/fair_compare/fair_compare.py" ]; then
    REPO="$SELF_DIR"
elif [ -f "./fair_compare/fair_compare.py" ]; then
    REPO="$(pwd)"
else
    REPO="${PH_REPO_DIR:-$HOME/ph_fit_compare}"
    if [ -d "$REPO/.git" ]; then
        git -C "$REPO" pull --ff-only
    else
        git clone "$REPO_URL" "$REPO"
    fi
fi
echo "repository: $REPO"

# --- 2. conda ---------------------------------------------------------------
step "2/6 conda"
module purge 2>/dev/null || true
CONDA_BASE=""
if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
elif [ -x "$HOME/miniforge3/bin/conda" ]; then
    CONDA_BASE="$HOME/miniforge3"
elif [ -x "$HOME/miniconda3/bin/conda" ]; then
    CONDA_BASE="$HOME/miniconda3"
else
    echo "installing Miniforge into $HOME/miniforge3"
    curl -fsSL -o "$HOME/miniforge.sh" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash "$HOME/miniforge.sh" -b -p "$HOME/miniforge3"
    rm -f "$HOME/miniforge.sh"
    CONDA_BASE="$HOME/miniforge3"
fi
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
echo "conda: $CONDA_BASE ($(conda --version))"

# --- 3. environment ---------------------------------------------------------
step "3/6 conda environment '$ENV_NAME'"
ENV_FILE="$REPO/fair_compare/hpc_tau/environment.yml"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda env update -n "$ENV_NAME" -f "$ENV_FILE"
else
    conda env create -n "$ENV_NAME" -f "$ENV_FILE"
fi
conda activate "$ENV_NAME"
echo "python: $(python --version)   R: $(R --version | head -1)"

# --- 4. mapfit ----------------------------------------------------------------
step "4/6 R packages deformula + mapfit (CRAN)"
Rscript -e 'options(repos = "https://cloud.r-project.org", Ncpus = 4)
            for (p in c("deformula", "mapfit"))
                if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
            library(mapfit)
            cat("mapfit", as.character(packageVersion("mapfit")), "\n")'

# --- 5. SPEM-Fit --------------------------------------------------------------
step "5/6 SPEM-Fit"
bash "$REPO/fair_compare/hpc_tau/build_spemfit.sh"

# --- 6. checks and a short test of every method ---------------------------------
step "6/6 checks"
python -c "import numpy, scipy, pandas, sklearn, torch; \
print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__, \
'| sklearn', sklearn.__version__, '| torch', torch.__version__)"
"$REPO/spemfit/build_linux/spemfit" 2>&1 | head -1 || true
cd "$REPO/fair_compare"
T="$(mktemp -d)"
for args in "phfit --k 8 --steps 50 --polish_iters 20 --threads 2" \
            "spem --variant paper --k 2 --workers 2" \
            "okamura --model cf1 --k 1 --workers 1" \
            "report"; do
    echo ">> $args"
    # shellcheck disable=SC2086
    python fair_compare.py $args --group cox_trace --ix 0 --n 10 --results "$T"
done
rm -rf "$T"

# remember where conda is, for the job scripts
echo "export CONDA_SH=$CONDA_BASE/etc/profile.d/conda.sh" > "$REPO/fair_compare/hpc_tau/conda_path.sh"

trap - ERR
cat <<EOF

=================================================================
INSTALL OK
  repository : $REPO
  conda env  : $ENV_NAME  ($CONDA_BASE)
  SPEM-Fit   : $REPO/spemfit/build_linux/spemfit

In every new terminal:
  source $CONDA_BASE/etc/profile.d/conda.sh && conda activate $ENV_NAME

Next:
  cd $REPO/fair_compare/hpc_tau
  check_my_partitions                       # your partition name
  python make_tasks.py --okamura_ph
  PARTITION=<partition> ONLY=phfit_n20 bash submit.sh   # first wave
  PARTITION=<partition> bash submit.sh                  # everything
=================================================================
EOF
