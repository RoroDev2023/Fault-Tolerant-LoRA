#!/bin/bash
#SBATCH --job-name=ink2-03d-weightstats
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# hpc-resources: cpu-only        (hpc/submit.sh then uses CPU_PARTITION and CPU_SBATCH_EXTRA, and no --gres)
# Step 15d Task 3 (no GPU). Submit after 03a: hpc/submit.sh hpc/03d_weight_stats.sbatch
# Per layer 0-19 and overall: mean |w| and RMS of the clean decoded experts (bf16, as the model holds them); for the
# 03a patterns adjacent p = 0.01 / 0.05 / 0.2 seed 0: relative Frobenius error ||W_faulty - W_clean|| / ||W_clean||
# and mean |change| per fault / mean |w|. -> $RESULTS_DIR/inkling2/weight_stats/weight_stats.json
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "03d weight statistics (CPU only)"
python scripts/hpc_inkling2.py weight-stats
