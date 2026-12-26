#!/bin/bash
# Double-click in Finder to open an isolated Python environment on macOS.
set -eu
cd "$(dirname "$0")"
if ! test -x .venv/bin/jupyter-lab; then
    /bin/bash Setup.command
fi
export TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=2
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/mpl"
export JUPYTER_DATA_DIR="$PWD/.cache/jupyter-data"
export PATH="$PWD/.venv/bin:$PATH"
exec .venv/bin/python -m jupyterlab DocLens.ipynb
