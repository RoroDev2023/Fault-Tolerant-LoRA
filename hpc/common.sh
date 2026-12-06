# shellcheck shell=bash
# Sourced by every hpc/ script: reads hpc/cluster.env, loads modules, activates .venv-inkling, sets the environment.
# Usage: source "$(dirname "$0")/common.sh" [--no-venv]

_hpc_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$_hpc_dir/cluster.env" ]]; then
    echo "ERROR: $_hpc_dir/cluster.env not found. cp hpc/cluster.env.example hpc/cluster.env and fill it in." >&2
    exit 1
fi
# shellcheck source=cluster.env.example
source "$_hpc_dir/cluster.env"

for _var in SLURM_ACCOUNT SLURM_PARTITION GPU_GRES REPO_DIR HF_HOME RESULTS_DIR PYTHON_BIN; do
    if [[ -z "${!_var:-}" || "${!_var}" == "FILL_ME" ]]; then
        echo "ERROR: set $_var in hpc/cluster.env" >&2
        exit 1
    fi
done

if command -v module >/dev/null 2>&1; then
    _nounset="${-//[^u]/}"
    set +u                  # module scripts may read unset variables
    module purge
    while IFS= read -r _module; do
        _module="${_module#"${_module%%[![:space:]]*}"}"
        _module="${_module%"${_module##*[![:space:]]}"}"
        if [[ -n "$_module" ]]; then module load "$_module"; fi
    done <<< "${MODULES:-}"
    if [[ -n "$_nounset" ]]; then set -u; fi
fi

export HF_HOME RESULTS_DIR REPO_DIR
export VENV_DIR="$REPO_DIR/.venv-inkling"
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$RESULTS_DIR/logs" "$RESULTS_DIR/inkling2"

if [[ "${1:-}" != "--no-venv" ]]; then
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        echo "ERROR: $VENV_DIR missing: run hpc/00_setup.sh first" >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
fi

cd "$REPO_DIR" || exit 1

hpc_banner() {
    echo "== $1 | job ${SLURM_JOB_ID:-none}${SLURM_ARRAY_TASK_ID:+ task $SLURM_ARRAY_TASK_ID} | $(hostname) | $(date -u +%FT%TZ)"
    echo "== commit $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null) on $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null)"
    if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; fi
    return 0
}
