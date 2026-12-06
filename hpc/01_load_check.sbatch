#!/bin/bash
#SBATCH --job-name=ink2-01-load
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
# Stage 3a, step 2. Submit with: hpc/submit.sh hpc/01_load_check.sbatch
# transformers' from_pretrained (bf16) vs our path (packed codes on CPU -> write_expert_weights -> bf16 on GPU):
# logits on 20 fixed prompts, max |diff|, argmax agreement, peak GPU memory. Exits non-zero on disagreement.
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "01 load check"
python scripts/hpc_inkling2.py load-check
