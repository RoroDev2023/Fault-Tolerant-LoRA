#!/bin/bash
#SBATCH --job-name=ink2-05a-ctlpatterns
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
# hpc-resources: cpu-only        (hpc/submit.sh then uses CPU_PARTITION and CPU_SBATCH_EXTRA, and no --gres)
# Step 15d Task 2a, part 1 (no GPU): the adjacent p = 0.5 (index 0) and p = 1.0 (index 1) control patterns, region all,
# seed 0, exactly as 03a: generation, 9-check audit, per-layer checksums -> patterns/adjacent-p{0.5,1}-all-seed0/.
# Submit with: hpc/submit.sh hpc/05a_control_patterns.sbatch
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "05a control patterns (CPU only)"
python scripts/hpc_inkling2.py control-pattern-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
