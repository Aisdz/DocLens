#!/bin/bash
# Use a project-only Python environment. No changes to global packages.
set -eu
cd "$(dirname "$0")"
if ! test -x .venv/bin/python; then
    if command -v python3.12 >/dev/null; then
        python3.12 -m venv .venv
    else
        python3 -m venv .venv
    fi
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
.venv/bin/python resources.py
echo "Setup complete. Open DocLens.ipynb with Open_DocLens.command."
