# Preliminary SRAM Capacity Study

## Fixed configuration

- ResNet-18, batch size 1, input 96x96
- 64x64 PE array
- Weight-stationary dataflow
- USER bandwidth: 160 elements/cycle
- Native SCALE-Sim with NumPy compatibility edits
- Configured SRAM per operand: 64 and 128 KiB

## Results

| Metric | 64 KiB | 128 KiB |
|---|---:|---:|
| Original cycles | 5917558 | 3426191 |
| Clustered dense-equivalent cycles | 5917558 | 3426191 |
| Clustered + LoRA cycles | 6076919 | 3585552 |
| Additional LoRA cycles | 159361 | 159361 |
| LoRA overhead (%) | 2.693 | 4.6513 |
| Baseline stalls | 5314977 | 2823610 |
| Baseline nonstall cycles | 602581 | 602581 |

## Observations

- Doubling configured SRAM reduces baseline cycles by 42.10%.
- Baseline stall cycles decrease by 46.87%.
- Baseline nonstall cycles remain unchanged.
- Absolute LoRA cycle cost remains unchanged.
- Relative LoRA overhead increases as baseline stalls decrease.

## Artifacts

The existing 64 KiB reports are under ../scalesim/.
The 128 KiB reports and provenance are under runs/128k/.
sram_comparison.csv consolidates both experiments.

## Limitations

- GEMM-only serial cycle summation.
- Native simulator memory-model limitations apply.
- No compressed-weight execution or fault timing is modeled.
- Configured SRAM follows native simulator word-size conventions.
- Historical 64 KiB provenance is less complete than the new run.
- Larger SRAM configurations are deferred until the target
  architecture is agreed upon.
