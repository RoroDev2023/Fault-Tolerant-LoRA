#!/bin/bash
#SBATCH --job-name=ink2-06-ppl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --array=0-6
# Step 15d Task 4b/4c, one H100 each: 0 clean, 1 adjacent p = 0.05 seed 0, 2 adjacent p = 0.2 seed 0,
# 3-6 the controls (p = 0.5, p = 1.0, random codes, zero codes).
# WikiText-2 raw test (pinned revision, setup/wikitext.json from 00c), first 100 x 1024 tokens, stride 1024 -> perplexity;
# last hidden state on 20 fixed prompts vs the clean model (same job, before the build) -> cosine. Task 1 check first.
# -> $RESULTS_DIR/inkling2/ppl/<name>/result.json
# Submit with: hpc/submit.sh hpc/06_ppl.sbatch [--dependency=afterok:<05a job id>]   (indices 3-4 need 05a)
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "06 perplexity + hidden-state drift"
python scripts/hpc_inkling2.py ppl-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
