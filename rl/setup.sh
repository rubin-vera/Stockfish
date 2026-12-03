#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
make -C src -j"${BUILD_JOBS:-8}" build ARCH=x86-64-avx2
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install python-chess
