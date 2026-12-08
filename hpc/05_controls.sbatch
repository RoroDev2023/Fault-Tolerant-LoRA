#!/bin/bash
#SBATCH --job-name=ink2-05-controls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
# Step 15d Task 2: positive controls, one H100 each, seed 0, layers 0-19:
#   0 adjacent p = 0.5   1 adjacent p = 1.0   (patterns from 05a; refuses before the GPU if their record.json is missing)
#   2 random codes (every code uniform on 0-15)   3 zero codes (every code = +0)   (deterministic transforms, checksummed)
# Task 1 check before evaluation (fails like 03c), then both SST-2 sets with per-example margins.
# -> $RESULTS_DIR/inkling2/controls/<name>/{result.json, margins_*.json[, transform.json]}
# Submit with: hpc/submit.sh hpc/05_controls.sbatch --dependency=afterok:<05a job id>
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "05 controls"
python scripts/hpc_inkling2.py control-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
