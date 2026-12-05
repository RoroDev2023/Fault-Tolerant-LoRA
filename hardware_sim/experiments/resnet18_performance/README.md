# ResNet-18: SCALE-Sim vs NVIDIA A100

## Experimental configuration

- ResNet-18 with CIFAR-10 classifier
- Batch size 1
- Input resolution 96x96
- K=16 clustered representation
- LoRA rank 4, alpha 4
- 21 adapted Conv2d/Linear layers

## SCALE-Sim

- Native upstream implementation with NumPy compatibility
- 64x64 PE array
- Weight-stationary dataflow
- 64 KiB configured SRAM per operand
- USER bandwidth 160 elements/cycle

## GPU

- NVIDIA A100-SXM4-80GB
- PyTorch 2.14.1+cu130
- Torchvision 0.29.1+cu130
- FP32, TF32 disabled
- PyTorch eager inference
- 100 warmup iterations
- 1000 measured iterations per configuration
- CUDA event timing
- Synthetic weights, seed 42

## Preliminary results

| Scenario | SCALE-Sim cycles | GPU mean latency |
|---|---:|---:|
| Original | 5,917,558 | 1.739172 ms |
| Clustered | 5,917,558 | 1.729931 ms |
| Clustered + LoRA | 6,076,919 | 3.173833 ms |

LoRA overhead relative to the original:
- SCALE-Sim: 2.693%
- GPU: 82.49%

## Reproduction

GPU benchmark:
hardware_sim/gpu/benchmark_resnet18.py

Offline comparison:
hardware_sim/gpu/compare_performance.py

## Limitations

- GPU measurements are a synthetic-weight pilot.
- Synthetic codebooks are evenly spaced, not fitted K-means.
- Actual trained checkpoints have not yet been benchmarked.
- SCALE-Sim covers serial GEMM operations only.
- GPU timing covers the complete ResNet forward pass.
- Clustered weights are reconstructed before GPU inference.
- Native compressed-weight execution is not modeled.
- Analytical encoded storage differs from GPU allocated memory.
- No architectural superiority claim is made.
- Known native SCALE-Sim memory-model issues are documented
  separately under upstream_characterization.

All raw GPU latency samples and selected simulator reports
are retained for offline analysis.
