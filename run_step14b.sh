#!/bin/zsh
# Step 14b: LoRA on Step 14a CTT bases (3 conditions x 3 patterns x 2 seeds x {faulty, BN-recalibrated faulty} = 36 runs),
# then 72 transfer evaluations. Unchanged Step 11c recipe on MPS. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) starting: resnet18_cifar10_lora14b_matrix ==="
.venv/bin/python scripts/run_device_lora_matrix.py --config configs/resnet18_cifar10_lora14b_matrix.json
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) finished: resnet18_cifar10_lora14b_matrix ==="
echo "=== ALL STEP 14B RUNS COMPLETE ==="
