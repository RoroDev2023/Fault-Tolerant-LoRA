# Native SCALE-Sim Characterization of ResNet-18

## Configuration

- ResNet-18, batch size 1, 96x96 input
- 21 Conv2d/Linear GEMMs
- 64x64 systolic array
- Weight-stationary dataflow
- 64 KiB configured SRAM per operand
- USER bandwidth: 160 elements/cycle
- Custom memory layouts disabled
- Ramulator disabled

## Baseline results

- Total cycles: 5,917,558
- Nonstall cycles: 602,581
- Stall cycles: 5,314,977
- Stall fraction: 89.82%
- Overall utilization: 1.3743%

## Findings

1. Three largest convolution workloads account for approximately
   91.4% of network-wide stall cycles.

2. All 1,619,254 stalls in the native layer4.0.conv2 run
   are attributed to filter memory.

3. The prefetch cursor bug limits unique filter-address coverage
   to 65,408 out of 2,359,296 required addresses.

4. The cursor correction restores complete address coverage,
   while retaining the same 8,417 prefetch calls.

5. Native hashed-buffer residency overestimates the active
   buffer by 32 elements in a deterministic reproduction.

6. Forward-order prefetching, reversed WS fold demand order,
   rounded hashed-window boundaries and circular advancement
   explain excessive refill generation.

7. The independent analytical replay reproduces the measured
   native prefetch counts and request-slot totals for four
   convolution workloads.

## Methodology

No new memory scheduling, prefetching, residency or timing
mechanisms are introduced in these reference experiments.

The cursor-corrected results are reported separately from
native upstream results.

The residency reproduction and analytical replay are
diagnostic tools, not simulator modifications.

## Limitations

- GEMM-only serial cycle summation, not end-to-end inference.
- Native DRAM request counts include padded request slots.
- Configured SRAM capacity follows upstream's logical-word
  convention.
- Analytical replay assumes dense unique filter addresses,
  full array folds, equal double-buffer partitions and
  disabled custom layouts.
- Full-network operand-level stall attribution remains incomplete.
- The proposed residency correction is not included.

Exploratory compressed-memory and exact-residency experiments
are excluded from this reference dataset.
