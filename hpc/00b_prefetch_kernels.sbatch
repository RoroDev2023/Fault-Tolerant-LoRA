#!/bin/bash
#SBATCH --job-name=ink2-00b-kernels
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# Step 15c-fix, after hpc/00_setup.sh and before every other job. Needs a GPU node WITH internet access.
#   hpc/submit.sh hpc/00b_prefetch_kernels.sbatch
# Downloads the pinned hub kernels into the kernels cache ($KERNELS_CACHE, else $HF_HOME/hub), each at its pinned
# revision and build folder: activation 4f0a0db9... torch-stable-abi210-cu130-x86_64-linux, einops 6e7a7a8c...
# torch-cuda, mamba-ssm e0af59c9... torch214-cu130-x86_64-linux (full pins in inkling2_kernels.py).
# Points the refs/vN files that offline loading resolves (activation v2, mamba-ssm v7, einops as mamba-ssm's
# metadata asks) at those revisions, checks files, refs and the build folder the kernels package selects, then
# imports each kernel in an offline subprocess and fails unless every loaded build is a pinned (revision, build).
# Writes $RESULTS_DIR/inkling2/setup/kernels.json. Every later job re-checks the cache and stops with a clear
# message if a kernel is missing or at another revision or build folder, or the kernels package is not 0.19.1.
set -euo pipefail
# shellcheck source=common.sh
source "${SLURM_SUBMIT_DIR:?submit with hpc/submit.sh}/hpc/common.sh"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
hpc_banner "00b prefetch kernels"
python scripts/hpc_inkling2.py prefetch-kernels
