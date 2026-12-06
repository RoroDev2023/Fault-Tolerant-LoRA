#!/bin/bash
#SBATCH --job-name=ink2-03-faults
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --array=0-54
# DEPRECATED: use hpc/03a_patterns.sbatch (CPU) then hpc/03b_eval.sbatch (GPU); this job holds a GPU during
# ~46 min of CPU-only pattern generation and audit per task. Kept working for comparison and reruns.
# Stage 3c. Submit with: hpc/submit.sh hpc/03_faults.sbatch   (after 02; refuses if the 80% gate failed)
# One task = one (mode, setting, region, pattern seed): src/fault_lora/evaluation/inkling2_hpc_tasks.task_grid().
# Pattern (regenerate + checksum), 9-check audit, faulty bf16 weights, both test sets. A finished task is skipped.
# Limit concurrency with e.g.: hpc/submit.sh hpc/03_faults.sbatch --array=0-54%8
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
hpc_banner "03 faults"
python scripts/hpc_inkling2.py fault-task --index "${SLURM_ARRAY_TASK_ID:?not an array task}"
