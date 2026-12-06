#!/bin/bash
# Stage 3a, step 1: run once, interactively, on a login (or data-transfer) node. No GPU needed.
#   bash hpc/00_setup.sh
# Creates $REPO_DIR/.venv-inkling from requirements-inkling.txt, downloads thinkingmachines/Inkling-2-Mini at the
# pinned revision into $HF_HOME (without mtp.safetensors) and the pinned SST-2 files into $RESULTS_DIR/inputs,
# checks every SHA-256 (checkpoint against the Hub's LFS hash, data against the TinyBERT manifest) and writes
# $RESULTS_DIR/inkling2/setup/setup.json. Safe to re-run: finished downloads are reused.
set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh" --no-venv
echo "== setup on $(hostname) at $(date -u +%FT%TZ), commit $(git rev-parse HEAD)"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 11), f"Python {sys.version} is not 3.11"'
python -m pip install --upgrade "pip<27"
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    python -m pip install --index-url "$TORCH_INDEX_URL" torch==2.14.1 torchvision==0.29.1
fi
python -m pip install -r requirements-inkling.txt
python -m pip freeze > "$RESULTS_DIR/inkling2/pip-freeze-setup.txt"
python -c 'import torch; print("torch", torch.__version__, "built for CUDA", torch.version.cuda)'

unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
python scripts/hpc_inkling2.py setup
echo "== setup done: $RESULTS_DIR/inkling2/setup/setup.json"
