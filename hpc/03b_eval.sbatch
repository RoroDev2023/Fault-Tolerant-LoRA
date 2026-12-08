#!/bin/bash
#SBATCH --job-name=ink2-03b-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-54
# Stage 3c, part 2 (GPU). Submit after 03a and 02:
#   hpc/submit.sh hpc/03b_eval.sbatch --dependency=afterok:<03a array job id>
# Same index mapping as 03a. Refuses to start (before touching the GPU) if patterns/<task>/record.json is missing or
# disagrees with pattern.json, the task or the checkpoint; refuses if the 80% gate failed. Does NOT re-run the audit.
# Regenerates every record from the seed while building the faulty bf16 weights, and stops on the first layer whose
# regenerated SHA-256 differs from the 03a record. Step 15d: before evaluating, checks that the faults reached the
# model (live expert parameters of layers 0-19 vs the clean decode, logits on 5 fixed prompts vs the same model before
# the build); on failure writes faults/<task>/reach_failed.json and exits 1 without evaluating.
# Then evaluates both test sets -> faults/<task>/result.json (with the check under "reach").
# A task whose result.json exists is skipped.
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "03b eval"
python scripts/hpc_inkling2.py eval-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
