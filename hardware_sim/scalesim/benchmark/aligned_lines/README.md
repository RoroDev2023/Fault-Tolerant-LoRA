# Removing SCALE-Sim's buffer-line rounding

**Result:** with one 8-line change to original SCALE-Sim, ResNet-18 on a 64 × 64
array runs in **602,581 cycles with zero stalls** at both 64 KiB and 128 KiB
buffers, instead of 5,917,558 and 3,426,191. That equals the pure compute time.
Every weight is loaded from DRAM once instead of up to 117 times. The stalls in
original SCALE-Sim come entirely from a rounding error in its buffer bookkeeping.

## The bug in one paragraph

SCALE-Sim keeps track of each read buffer in "lines" of 1/100 of the buffer,
rounded up: 656 values for a 64 KiB buffer. It treats a whole number of lines
as resident, so the half of the buffer in use is counted as 50 lines = 32,800
values although only 32,768 were loaded. Its chunk edges then fall inside the
array's 4,096-weight folds. The array loads each fold bottom row first, so it
asks for the split row last, after the buffer has moved to the next chunk, and
32 weights look like they are behind the buffer. SCALE-Sim's buffer only moves
forward, so it loads every chunk to the end of the layer and wraps around to
reach them (71 chunk loads in layer4.0.conv2), 116 times in that layer. Arya
traced this mechanism on `feat/scalesim-memory-study`
(`hardware_sim/scalesim/experiments/upstream_characterization/`).

## The change

[`../../patches/aligned-lines.patch`](../../patches/aligned-lines.patch), against
upstream [scalesim-project/SCALE-Sim](https://github.com/scalesim-project/SCALE-Sim)
at `87fd03d4ab3ac800119fc88904440c6da420226b` (upstream HEAD on 7 Dec 2026, which
includes PR #169). No other changes to SCALE-Sim.

With `SCALESIM_ALIGNED_LINES=1`, `read_buffer.prepare_hashed_buffer` uses the
largest line size, no bigger than upstream's, that divides both buffer halves
exactly (512 for 64 KiB, 1,024 for 128 KiB). The in-use half is then exactly
32,768 values, so chunk edges line up with the folds. Unset or `0`, SCALE-Sim
behaves exactly as upstream.

## Setup

| | |
|:--|:--|
| Workload | ResNet-18, 96 × 96 input, 21 conv/linear GEMMs ([`original_gemm.csv`](original_gemm.csv), from Arya's branch) |
| Config | [`ws64x64_64k_bw160.cfg`](ws64x64_64k_bw160.cfg), from Arya's branch: 64 × 64, weight-stationary, USER bandwidth 160 words/cycle (bank fields), custom layouts off |
| Buffers | ifmap, filter and ofmap SRAM all set to the same size (64 or 128 KiB), as in Arya's runs; 1 byte per value (upstream convention) |
| Software | Python 3.9.6 (macOS) and 3.12.3 (Linux), NumPy 2.0.2, pandas 2.3.3 |

## Results

Full network. Our reruns of original SCALE-Sim reproduce Arya's runs at the
same revision and config exactly, layer by layer, at both sizes
([`results/resnet18_original_64k_per_layer.csv`](results/resnet18_original_64k_per_layer.csv),
[`results/resnet18_original_128k_per_layer.csv`](results/resnet18_original_128k_per_layer.csv);
hers: [`arya_original_64k_per_layer.csv`](arya_original_64k_per_layer.csv),
[`arya_original_128k_per_layer.csv`](arya_original_128k_per_layer.csv)).

| Buffers | SCALE-Sim | Total cycles | Stall cycles | Compute cycles |
|:--|:--|--:|--:|--:|
| 64 KiB | original | 5,917,558 | 5,314,977 | 602,581 |
| 64 KiB | rounding removed | **602,581** | **0** | 602,581 |
| 128 KiB | original | 3,426,191 | 2,823,610 | 602,581 |
| 128 KiB | rounding removed | **602,581** | **0** | 602,581 |

The eight layers that stall in original SCALE-Sim (total cycles, stall cycles in brackets):

| Layer | Original, 64 KiB | Original, 128 KiB | Rounding removed (both) |
|:--|--:|--:|--:|
| layer3.0.conv1 | 23,621 (7,350) | 16,271 (0) | 16,271 (0) |
| layer3.0.conv2 | 97,781 (65,238) | 51,063 (18,520) | 32,543 (0) |
| layer3.1.conv1 | 97,781 (65,238) | 51,063 (18,520) | 32,543 (0) |
| layer3.1.conv2 | 97,781 (65,238) | 51,063 (18,520) | 32,543 (0) |
| layer4.0.conv1 | 311,462 (254,151) | 231,909 (174,598) | 57,311 (0) |
| layer4.0.conv2 | 1,733,877 (1,619,254) | 979,107 (864,484) | 114,623 (0) |
| layer4.1.conv1 | 1,733,877 (1,619,254) | 979,107 (864,484) | 114,623 (0) |
| layer4.1.conv2 | 1,733,877 (1,619,254) | 979,107 (864,484) | 114,623 (0) |

layer4.0.conv2 at 64 KiB, both runs on the same machine
([`results/layer4_64k_summary.csv`](results/layer4_64k_summary.csv)):

| | Original | Rounding removed |
|:--|--:|--:|
| DRAM filter reads | 276,077,600 | 2,361,600 |
| Times the weights are loaded | 117.0× | 1.0× |
| Simulator run time | 62 min | 14 s |

Per-layer results with the rounding removed:
[`results/resnet18_no_rounding_per_layer.csv`](results/resnet18_no_rounding_per_layer.csv).

## Notes and limits

- **Load factors above 1× in small layers are counting, not reloading.**
  SCALE-Sim counts each chunk load at the full chunk size in request slots. A
  layer slightly bigger than one chunk (layer1, 36,864 weights at 64 KiB) shows
  1.78×, and the 5,120-weight fc layer shows 6.41×. None of them stall.
- **Arya's exact-buffer-tracking patch is not needed for these runs.** Removing
  the rounding alone removes every stall, which answers which of her changes
  matters for this workload.
- **The forward-only wrap-around is still in the code.** This change removes the
  trigger here: chunk edges line up with the folds because 32,768 is a multiple
  of 4,096. A request for data just behind the buffer would still cause a full
  lap, for example with fold sizes that don't divide the chunk, or in the
  input- and output-stationary dataflows, which this test does not cover.
- **Not yet rerun:** other array sizes and the LoRA GEMMs. Original SCALE-Sim
  on the full network took 41 min (64 KiB) and 10 min (128 KiB) on a Linux
  workstation; with the rounding removed, 48 s each.

## Reproduce

From the repository root, with a SCALE-Sim checkout at `87fd03d` that has the
patch applied (`git apply hardware_sim/scalesim/patches/aligned-lines.patch`):

```sh
export PYTHONPATH=/path/to/SCALE-Sim
# both modes for one layer (the original mode takes about an hour)
python -W ignore::DeprecationWarning hardware_sim/scalesim/benchmark/aligned_lines_test.py \
    --layers layer4.0.conv2 --sram-kb 64 --tag layer4
# full network with the rounding removed (under a minute per size)
python -W ignore::DeprecationWarning hardware_sim/scalesim/benchmark/aligned_lines_test.py \
    --sram-kb 64 128 --modes aligned --tag resnet18
```

Results go to `results/hardware_sim/scalesim_aligned_lines/<tag>/`
(`summary.csv`, `per_layer.csv` and the SCALE-Sim reports).
