#!/bin/bash
# One-time setup on the TAU HPC login node (slurmlogin.tau.ac.il).
#   bash fair_compare/hpc_tau/setup_tau.sh
# Needs internet access (conda-forge, CRAN, PyTorch wheels).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# 1. conda: use a module if the cluster has one, else Miniconda in $HOME
if ! command -v conda >/dev/null 2>&1; then
    module load miniconda 2>/dev/null || module load anaconda 2>/dev/null || true
fi
if ! command -v conda >/dev/null 2>&1; then
    if [ ! -x "$HOME/miniconda3/bin/conda" ]; then
        echo "installing Miniconda into $HOME/miniconda3"
        curl -fsSL -o /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
        bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
        rm -f /tmp/miniconda.sh
    fi
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi

# 2. the environment (Python, R, compilers)
if conda env list | grep -q "^phcompare "; then
    conda env update -n phcompare -f "$HERE/environment.yml"
else
    conda env create -f "$HERE/environment.yml"
fi
conda activate phcompare

# 3. mapfit (Okamura's EM) from CRAN, into the env's R library
Rscript -e 'options(repos = "https://cloud.r-project.org");
            for (p in c("deformula", "mapfit")) if (!requireNamespace(p, quietly = TRUE)) install.packages(p);
            cat("mapfit", as.character(packageVersion("mapfit")), "\n")'

# 4. SPEM-Fit
bash "$HERE/build_spemfit.sh"

# 5. smoke test: tiny runs of every method on one trace
cd "$REPO/fair_compare"
export SMOKE_DIR="$(mktemp -d)"
python - <<'EOF'
import os, subprocess, sys
base = [sys.executable, "fair_compare.py"]
common = ["--group", "cox_trace", "--ix", "0", "--n", "10", "--workers", "2", "--results", os.environ["SMOKE_DIR"]]
for extra in (["phfit", "--k", "8", "--steps", "50", "--polish_iters", "20", "--threads", "2"],
              ["spem", "--variant", "paper", "--k", "2"],
              ["okamura", "--model", "cf1", "--k", "1"],
              ["report"]):
    print(">>", " ".join(extra), flush=True)
    subprocess.run(base + extra + common, check=True)
EOF
rm -rf "$SMOKE_DIR"
echo "setup OK"
