#!/bin/bash
#SBATCH --job-name=ink2-01b-diag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
# Step 15c-fix: diagnose the 01 load-check failure. Submit with: hpc/submit.sh hpc/01b_decode_diag.sbatch
# Loads the model exactly as 01 does while tracing transformers' loader; compares the runtime expert tensors of
# layers 0, 1, 19 with every decode variant x layout; repeats the 20-prompt logit check with the closest variant.
# Changes no code path. Output: $RESULTS_DIR/inkling2/diag/decode_diag.json; the log ends in "DIAG DONE".
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "01b decode diag"
python scripts/diag_inkling2_decode.py --layers 0,1,19
