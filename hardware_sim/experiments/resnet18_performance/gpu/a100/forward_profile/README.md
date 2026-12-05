# ResNet-18 Forward-Pass Profiling

## Configuration

- NVIDIA A100-SXM4-80GB
- FP32, TF32 disabled
- Batch size 1, input 1x3x96x96
- Synthetic dense-equivalent weights
- K=16, LoRA rank=4, alpha=4
- 100 warmup iterations
- 20 profiled iterations, 19 used for timing summaries

## Results

| Metric | Original | Clustered | Clustered + LoRA |
|---|---:|---:|---:|
| Graph operators | 69 | 69 | 153 |
| GEMM operators | 21 | 21 | 63 |
| CUDA kernels | 82 | 82 | 206 |
| Conv/Linear duration (ms) | 1.303186 | 1.197553 | 1.834069 |
| Total kernel duration (ms) | 1.446024 | 1.327160 | 2.052818 |
| Unprofiled latency (ms) | 1.739172 | 1.729931 | 3.173833 |
| Unmatched kernels | 0 | 0 | 0 |

## Reproduction

Scripts are retained under hardware_sim/gpu/.

The original profiling script successfully exported the
original trace before its post-processing assertion failed.
profile_forward_capture.py captured the remaining scenarios.
analyze_forward_trace.py performs offline kernel attribution.

Raw traces are archived externally. The archive SHA-256
checksum is included in this directory.

## Limitations

- Synthetic weights, not trained checkpoints.
- Dense reconstructed clustered weights.
- Profiling introduces execution overhead.
- Kernel duration is not equivalent to inference latency.
- Original and clustered traces were captured separately.
- SCALE-Sim covers GEMM operations only.
- No full accelerator forward-pass timing claim is made.
