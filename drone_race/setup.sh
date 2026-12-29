#!/bin/bash
# Gets the racing simulator and installs it in its own environment (about 1.7 GB). Needs git and Python 3.12 or 3.13.
set -e
cd "$(dirname "$0")"
[ -d simulator ] || git clone https://github.com/learnsyslab/lsy_drone_racing simulator
git -C simulator checkout -q b68b703351f7c964197a1bf8e2d871dc7079674e  # the version this was tested with
PYTHON=$(command -v python3.12 || command -v python3.13 || true)
[ -n "$PYTHON" ] || { echo "Python 3.12 or 3.13 is needed"; exit 1; }
"$PYTHON" -m venv .venv
.venv/bin/pip install -q -e simulator torch wandb pillow
echo "Ready. Next: drone_race/.venv/bin/python drone_race/train.py"
