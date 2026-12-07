# ResNet-18 | Accelerator Performance Study

**Fault-tolerant LoRA · Preliminary performance characterization**

Can a custom MLC-backed systolic accelerator execute fault-recovery LoRA efficiently enough to justify its development for edge inference? This study compares native SCALE-Sim GEMM schedules against actual NVIDIA A100 forward passes, and isolates the effects of SRAM capacity, adapter computation and weight representation size.

> **Status:** Synthetic-weight pilot; trained-checkpoint benchmarking and the MLC memory/decoder architecture are pending. The results do not yet establish an end-to-end accelerator speedup.

## At a glance

| Finding | Result |
|:--|--:|
| A100 mean latency, original → clustered + LoRA | 1.739 → 3.174 ms |
| A100 LoRA overhead vs clustered (matched base) | +83.47% |
| SCALE-Sim LoRA overhead, 64 / 128 KiB | +2.69% / +4.65% |
| Baseline cycle reduction, 64 → 128 KiB | 42.10% |
| Analytical weight storage, original → clustered + LoRA | 42.62 → 11.21 MiB |
| Conditional 128 KiB + LoRA timing at 1.41 GHz | 2.560 ms (GEMMs incl. prefetch) |

## 1. Experimental setup

| Parameter | Configuration |
|:--|:--|
| Model | ResNet-18, CIFAR-10 classifier; input 1 × 3 × 96 × 96 |
| Scenarios | Original; clustered (K=16); clustered + unmerged LoRA |
| LoRA | Rank 4, alpha 4; 21 Conv2d/Linear layers; 42 additional GEMMs |
| Simulator | Native SCALE-Sim, revision `87fd03d4ab3ac800119fc88904440c6da420226b`, with local NumPy compatibility edits |
| Systolic array | 64 × 64, weight-stationary, USER BW160 elements/cycle |
| Configured SRAM | 64 or 128 KiB per operand (native word-size convention) |
| GPU | NVIDIA A100-SXM4-80GB; PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130 |
| GPU timing | FP32, TF32 disabled, eager inference, 100 warmups + 1,000 timed forwards, CUDA events |
| Profiling | 20 captured forwards per scenario; first omitted from timing summaries; zero unmatched kernels |
| Weights | Synthetic, seed 42; equally spaced codebooks, dense reconstruction before inference |

The GPU measures the complete forward pass. SCALE-Sim sums convolution/linear GEMM cycles serially, with no explicit inter-layer graph scheduling, non-GEMM hardware, codebook decoding or MLC timing. The clustered baseline has identical dense GEMM geometry to the original, so its simulator cycles are inferred rather than independently simulated.

## 2. Native SCALE-Sim and A100 measurements

| Scenario | 64 KiB cycles | 128 KiB cycles | A100 mean (ms) | A100 median (ms) | A100 P95 (ms) |
|:--|--:|--:|--:|--:|--:|
| Original | 5,917,558 | 3,426,191 | 1.7392 | 1.7367 | 1.7565 |
| Clustered | 5,917,558* | 3,426,191* | 1.7299 | 1.7290 | 1.7415 |
| Clustered + LoRA | 6,076,919 | 3,585,552 | 3.1738 | 3.1370 | 3.3802 |

\* Inferred dense-equivalent cycles. The reported total-cycle convention excludes the extra initial-prefetch component; see Section 4 for prefetch-inclusive timing.

| LoRA overhead | Native 64 KiB | Native 128 KiB | A100 full forward |
|:--|--:|--:|--:|
| Relative to original | +2.693% | +4.6513% | +82.49% |
| Relative to clustered | +2.693% | +4.6513% | +83.47% |

The matched-base comparison is clustered versus clustered + LoRA. Original + LoRA without clustering was not measured on the GPU; it should be added if a clean-base control is required. The small original/clustered GPU difference does not establish compressed-execution speedup.

## 3. SRAM capacity sensitivity

![Baseline nonstall and stall cycle breakdown](figures/sram_sensitivity.svg)

| Metric | 64 KiB | 128 KiB |
|:--|--:|--:|
| Baseline stalls | 5,314,977 | 2,823,610 |
| Baseline nonstall cycles | 602,581 | 602,581 |
| Baseline stall fraction | 89.82% | 82.41% |
| Cycle-weighted overall utilization | 1.374% | 2.374% |
| Additional LoRA cycles | 159,361 | 159,361 |
| Additional LoRA cycles, prefetch-inclusive | 167,343 | 171,641 |

Doubling configured capacity lowers the baseline by 2,491,367 cycles, entirely through the reduction in reported stalls. The absolute adapter cost is unchanged under the total-cycle convention, while its relative overhead increases as the baseline becomes faster. Known native refill and address-coverage issues limit physical interpretation; larger capacities are deferred until the target architecture is agreed upon.

## 4. Frequency-normalized comparison

The saved A100 metadata reports an idle SM clock of 210 MHz and a maximum SM clock of 1,410 MHz. The actual clock during inference was not recorded. **1.41 GHz is an illustrative reference frequency, not a measured GPU operating frequency or verified accelerator Fmax.**

- Estimated elapsed GPU clock cycles = measured GPU latency × assumed GPU frequency.
- Conditional accelerator time = native simulator cycles / assumed accelerator frequency.

![Measured GPU latency versus conditional simulator timing](figures/latency.svg)

| Scenario | GPU equivalent cycles at 1.41 GHz | 64 KiB estimated ms¹ | 128 KiB estimated ms¹ |
|:--|--:|--:|--:|
| Original | 2,452,233 | 4.201 | 2.438 |
| Clustered | 2,439,203 | 4.201* | 2.438* |
| Clustered + LoRA | 4,475,104 | 4.320 | 2.560 |

¹ Prefetch-inclusive serial GEMM counts (64 KiB: 5,923,357 / 6,090,700; 128 KiB: 3,437,963 / 3,609,604 for baseline / baseline+LoRA). The clustered row is inferred. The GPU equivalent cycles are estimates, not hardware-counter measurements.

For the 128 KiB LoRA case, the measured GPU time (3.174 ms) divided by the conditional GEMM time (2.560 ms) is **1.240×**. At this reference frequency the numerical margin is **0.614 ms** for remaining costs under an additive timing assumption. This is not a validated end-to-end speedup: the simulator omits non-GEMM work and compressed-weight execution and does not model full graph scheduling.

### Break-even accelerator frequency

The frequency at which the prefetch-inclusive GEMM estimate equals measured GPU latency is `f = C / T_GPU`.

| SRAM | Original vs A100 | Clustered vs A100 | Clustered + LoRA vs A100 |
|:--|--:|--:|--:|
| 64 KiB | 3.406 GHz | 3.424 GHz | 1.919 GHz |
| 128 KiB | 1.977 GHz | 1.987 GHz | **1.137 GHz** |

These are GEMM-only reference thresholds, not validated minimum operating frequencies for the physical chip. Additional serialized costs increase the required frequency; changes to scheduling or memory behavior may change the underlying cycle counts.

## 5. Full forward-pass profiling

![A100 kernel-duration breakdown by operator group](figures/operator_breakdown.svg)

| Metric | Original | Clustered | Clustered + LoRA |
|:--|--:|--:|--:|
| PyTorch FX operator nodes | 69 | 69* | 153 |
| GEMM-equivalent operator nodes | 21 | 21* | 63 |
| CUDA kernels per forward | 82 | 82 | 206 |
| Conv/Linear duration (ms) | 1.303186 | 1.197553 | 1.834069 |
| Other kernel duration (ms) | 0.142838 | 0.129607 | 0.218749 |
| Total kernel duration (ms) | 1.446024 | 1.327160 | 2.052818 |
| Conv/Linear share of summed duration | 90.12% | 90.23% | 89.34% |
| Unmatched kernels | 0 | 0 | 0 |

\* Graph geometry inferred from the original dense model. LoRA adds 42 convolution/linear nodes, 21 scale nodes and 21 addition nodes. The matched-base Conv/Linear kernel duration increases by 53.15%; total full-forward latency increases by 83.47%. These distinct timing metrics must not be interchanged. Profiling perturbs execution, and original/clustered traces were captured separately; the profiler's within-span gaps are not normal inference launch overhead. GPU operator coverage does not establish an equivalent fraction of accelerator cycles.

## 6. Weight representation size

![Analytical weight representation storage](figures/weight_storage.svg)

| Metric | Original | Clustered | Clustered + LoRA |
|:--|--:|--:|--:|
| Analytical weight storage (MiB) | 42.62 | 10.66 | 11.21 |
| Peak GPU allocated memory (MiB) | 77.02 | 77.02 | 77.58 |

Analytical storage counts Conv/Linear weights, using FP32 dense weights, one uint8 index per clustered weight, 16 FP32 codebook entries per layer and FP32 adapter weights. It excludes other parameters, buffers and metadata. The clustered + LoRA representation is about 73.69% smaller than the original; the GPU allocation does not realize this saving because dense reconstruction occurs before the forward pass.

## 7. Evidence and reproducibility

| Artifact | Location |
|:--|:--|
| GPU benchmark and original simulator comparison | [performance_comparison.csv](performance_comparison.csv) |
| All 3,000 GPU latency samples | [benchmark.json](gpu/a100/benchmark.json) |
| GPU metadata and clocks | [gpu_details.txt](gpu/a100/gpu_details.txt) |
| 64 KiB simulator reports | [scalesim/](scalesim/) |
| SRAM comparison and methodology | [sram_sweep/](sram_sweep/) |
| 128 KiB configuration, simulator patch and provenance | [runs/128k/provenance/](sram_sweep/runs/128k/provenance/) |
| Forward graphs and operator profiles | [forward_profile/](gpu/a100/forward_profile/) |
| Historical trace capture and analysis scripts | [hardware_sim/gpu/](../../gpu/) |
| Native GEMM runner | [run_gemm.py](../../scalesim/run_gemm.py) |
| Simulator memory-model investigation | [upstream_characterization/](../../scalesim/experiments/upstream_characterization/) |

The raw CUDA profile archive is retained outside Git; its checksum is saved with the forward-profile artifacts. The historical 64 KiB run has less complete provenance than the 128 KiB run. Recreate the README figures from the committed CSVs (standard-library Python only):

```bash
python3 hardware_sim/experiments/resnet18_performance/build_performance_figures.py
```

No simulator or GPU runs are required to rebuild the figures.

## 8. Open architectural decisions

- Target MLC-backed accelerator clock, SRAM capacity, memory bandwidth and latency.
- Compressed-weight storage location, decoder placement and possible overlap with computation.
- Non-GEMM operations, inter-layer data movement and end-to-end timing scope.
- Benchmarking actual trained checkpoints; clean-base LoRA control and fault-recovered adapters.
- Latency, energy and area targets for an edge accelerator, with an appropriate deployment baseline.

**Current conclusion:** The native simulator exhibits substantially lower *relative* LoRA GEMM overhead than the measured A100 eager forward-pass overhead. The 128 KiB conditional timing comparison motivates further architecture evaluation, not a hardware superiority claim.
