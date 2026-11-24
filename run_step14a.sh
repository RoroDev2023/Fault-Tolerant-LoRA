#!/bin/zsh
# Step 14a: CTT device faults on the retrained ResNet-18 (4 conditions x 2 mappings x 5 seeds = 40, plus the
# fault-free reference); no repair and BatchNorm recalibration. Evaluation only. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) starting: resnet18_cifar10_ctt_faults ==="
.venv/bin/python scripts/run_device_fault_sweep.py --config configs/resnet18_cifar10_ctt_faults.json
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) finished: resnet18_cifar10_ctt_faults ==="
echo "=== ALL STEP 14A RUNS COMPLETE ==="
