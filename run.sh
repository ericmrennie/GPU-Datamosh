#!/usr/bin/env bash
# Creates a virtual environment (once), installs requirements, and runs one of the scripts.
#
# Usage:
#   ./run.sh                      # runs 06_gpu_flow.py
#   ./run.sh 04_cpu_mosh.py       # runs any other script in this folder
#   ./run.sh 05_gpu_warp.py

# in the terminal:
# chmod +x run.sh
# ./run.sh                    # runs 06_gpu_flow.py
# ./run.sh 04_cpu_mosh.py     # or name any other script

# always work from the folder this script lives in, so "shaders/..." and "./assets/..." paths resolve
cd "$(dirname "$0")"

VENV_DIR=".venv"
SCRIPT="${1:-06_gpu_flow.py}"
PYTHON="${PYTHON:-python3}"

if [ ! -f "$SCRIPT" ]; then
    echo "Error: $SCRIPT not found in $(pwd)"
    exit 1
fi

# create the venv the first time
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR ..."
    "$PYTHON" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# reinstall only when requirements.txt has changed since the last install
STAMP="$VENV_DIR/.requirements.stamp"
if [ ! -f "$STAMP" ] || [ requirements.txt -nt "$STAMP" ]; then
    echo "Installing dependencies ..."
    pip install --upgrade pip
    pip install -r requirements.txt
    touch "$STAMP"
fi

echo "Running $SCRIPT (press q in the window to quit, r to reset the mosh) ..."
python "$SCRIPT"
