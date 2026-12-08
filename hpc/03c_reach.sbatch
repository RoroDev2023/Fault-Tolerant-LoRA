#!/bin/bash
#SBATCH --job-name=ink2-03c-reach
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --array=0-54
# Step 15d Task 1 for the FINISHED 03b tasks (same index mapping as 03a/03b). Submit with:
#   hpc/submit.sh hpc/03c_reach.sbatch                 # or --array=5,10,20 for a subset
# Refuses (before the GPU) unless faults/<task>/result.json (03b) and patterns/<task>/record.json (03a) exist and agree.
# Loads the model, takes clean logits on 5 fixed prompts, rebuilds the faulty weights (03a checksums verified), compares
# the LIVE expert parameters of layers 0-19 with the clean CPU decode (differing elements = value-changing faults after
# the bf16 cast?), takes the logits again, then re-scores sst2-validation-872 and compares with the 03b margins.
# Fails (exit 1, reach.json with "passed": false) if 0 elements differ while faults change values, or if elements
# differ but the logits do not. Writes faults/<task>/reach.json; a task whose reach.json exists is skipped.
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "03c reach check"
python scripts/hpc_inkling2.py reach-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
