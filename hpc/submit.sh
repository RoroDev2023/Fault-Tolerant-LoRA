#!/bin/bash
# Submit one hpc/*.sbatch with the account, partition, GPU and log path from hpc/cluster.env.
#   hpc/submit.sh hpc/01_load_check.sbatch
#   hpc/submit.sh hpc/03a_patterns.sbatch --array=0-9   # extra sbatch flags override the script's (e.g. a subset)
#   hpc/submit.sh hpc/03b_eval.sbatch --dependency=afterok:<03a job id>
# A script with the line "# hpc-resources: cpu-only" goes to CPU_PARTITION with CPU_SBATCH_EXTRA and no --gres;
# every other script goes to SLURM_PARTITION with GPU_GRES and SBATCH_EXTRA.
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
if grep -q '^# hpc-resources: cpu-only' "$job"; then
    if [[ -z "${CPU_PARTITION:-}" || "$CPU_PARTITION" == "FILL_ME" ]]; then
        echo "ERROR: set CPU_PARTITION in hpc/cluster.env for CPU-only jobs ($(basename "$job"))" >&2
        exit 1
    fi
    resources=(--partition="$CPU_PARTITION")
    extra="${CPU_SBATCH_EXTRA:-}"
else
    resources=(--partition="$SLURM_PARTITION" --gres="$GPU_GRES")
    extra="${SBATCH_EXTRA:-}"
fi
cd "$REPO_DIR"        # jobs find hpc/common.sh through $SLURM_SUBMIT_DIR
# shellcheck disable=SC2086
sbatch --chdir="$REPO_DIR" --account="$SLURM_ACCOUNT" "${resources[@]}" \
    --output="$log" --error="$log" $extra "$@" "$job"
