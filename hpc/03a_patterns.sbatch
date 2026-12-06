#!/bin/bash
#SBATCH --job-name=ink2-03a-patterns
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-54
# hpc-resources: cpu-only        (hpc/submit.sh then uses CPU_PARTITION and CPU_SBATCH_EXTRA, and no --gres)
# Stage 3c, part 1 (no GPU). Submit with: hpc/submit.sh hpc/03a_patterns.sbatch   (needs only 00 setup)
# One task = one (mode, setting, region, pattern seed): src/fault_lora/evaluation/inkling2_hpc_tasks.task_grid(),
# the same index mapping as 03b. Generates the pattern, runs the 9-check audit, writes per-layer SHA-256 checksums:
# $RESULTS_DIR/inkling2/patterns/<task>/{pattern.json, audit.json, record.json}. record.json is written last;
# a task whose record.json exists is skipped. Limit concurrency with e.g. --array=0-54%16.
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "03a patterns (CPU only)"
python scripts/hpc_inkling2.py pattern-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
