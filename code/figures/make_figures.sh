#!/bin/bash
# Regenerate every figure of the manuscript (vector PDF + 300-dpi PNG in manuscript/figures/).
# Needs Python 3 with numpy, scipy, matplotlib, python-flint. Usage: code/figures/make_figures.sh [PYTHON]
# Runs at most 4 scripts at once, nice 19.
set -euo pipefail
cd "$(dirname "$0")"
PY=${1:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=..
ls fig_[0-9][0-9]_*.py | xargs -P 4 -I{} nice -n 19 "$PY" {}
echo "figures written to ../../manuscript/figures/"
