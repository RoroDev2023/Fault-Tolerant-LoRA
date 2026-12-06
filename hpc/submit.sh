#!/bin/bash
# Submit one hpc/*.sbatch with the account, partition, GPU and log path from hpc/cluster.env.
#   hpc/submit.sh hpc/01_load_check.sbatch
#   hpc/submit.sh hpc/03_faults.sbatch --array=0-9      # extra sbatch flags override the script's (e.g. a subset)
set -euo pipefail
if [[ $# -lt 1 || ! -f "$1" ]]; then
    echo "usage: hpc/submit.sh hpc/<job>.sbatch [extra sbatch flags]" >&2
    exit 1
fi
job="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
shift
# shellcheck source=common.sh
source "$(dirname "$0")/common.sh" --no-venv
log="$RESULTS_DIR/logs/%x-%j.out"
if grep -q '^#SBATCH --array' "$job"; then
    log="$RESULTS_DIR/logs/%x-%A_%a.out"
fi
cd "$REPO_DIR"        # jobs find hpc/common.sh through $SLURM_SUBMIT_DIR
# shellcheck disable=SC2086
sbatch --chdir="$REPO_DIR" --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" --gres="$GPU_GRES" \
    --output="$log" --error="$log" ${SBATCH_EXTRA:-} "$@" "$job"
