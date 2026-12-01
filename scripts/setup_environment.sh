#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT}/environment.yml"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda is not on PATH. Install Miniconda/Anaconda in WSL first." >&2
  exit 1
fi

if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -qx 'neurochunk'; then
  echo "ERROR: Conda environment 'neurochunk' already exists." >&2
  echo "No environment was modified. Inspect it first, or choose a new name in environment.yml." >&2
  exit 2
fi

echo "Creating isolated Conda environment from: ${ENV_FILE}"
echo "This does not modify base or any existing environment."
conda env create --file "${ENV_FILE}"

echo
echo "Environment created. Activate it with:"
echo "  conda activate neurochunk"
echo
echo "Then run:"
echo "  python scripts/phase0_environment.py"
echo "  PYTHONPATH=src pytest -q"
