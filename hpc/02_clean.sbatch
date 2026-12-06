#!/bin/bash
#SBATCH --job-name=ink2-02-clean
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
# Stage 3b. Submit with: hpc/submit.sh hpc/02_clean.sbatch   (after 01 passed)
# 1-3: prompt format chosen on prompt-selection-500, clean accuracy and margins on both test sets, 80% gate.
# 4: timing benchmark, 30 LoRA option A steps and 10 option B steps (batch 8, checkpointing), only if the gate passed.
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "02 clean"
python scripts/hpc_inkling2.py clean
if ! python -c 'import json, os, sys; g = json.load(open(os.environ["RESULTS_DIR"] + "/inkling2/clean/gate.json")); sys.exit(0 if g["passed"] or os.environ.get("INKLING2_IGNORE_GATE") == "1" else 1)'; then
    echo "WARNING: gate failed; skipping the benchmark. Stage 3c will refuse to run. Inspect $RESULTS_DIR/inkling2/clean first."
    exit 0
fi
python scripts/hpc_inkling2.py benchmark --option A --steps 30
python scripts/hpc_inkling2.py benchmark --option B --steps 10
