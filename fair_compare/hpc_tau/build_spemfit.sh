#!/bin/bash
# Build SPEM-Fit (G. Horvath) for Linux into spemfit/build_linux/spemfit.
# Run from anywhere, with a g++ on the PATH (the conda env, or `module load gcc`).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$REPO/spemfit"
OUT="$SRC/build_linux"
mkdir -p "$OUT"
CXX="${CXX:-g++}"
echo "building SPEM-Fit with $($CXX --version | head -1)"
cd "$SRC"
"$CXX" -O3 -funroll-loops -std=c++11 -fopenmp \
    -o "$OUT/spemfit" \
    trace.cpp spemfit.cpp spemmain.cpp hermap.cpp mixturedensmap.cpp specmap.cpp febmap.cpp
echo "built $OUT/spemfit"
