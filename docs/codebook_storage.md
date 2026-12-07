# Codebook storage and precision

How much extra storage the codebooks need when clustered weights are stored as
one index per multi-level cell (MLC), and how the codebooks could be made more
precise at a known storage cost.

## What the codebook is

Each clustered layer has a **codebook** of k = 16 representative weight values
(Step 4). Every weight in the layer is stored as a 4-bit **index** saying which
of the 16 values it is. One 16-level cell holds exactly one index, so the
indices fill the MLC with no wasted levels. At read time the chip turns each
index back into a weight:

```
MLC cell (on chip) --index 11--> codebook lookup table (on chip, 16 entries) --value--> systolic array
```

k = 16 matches the 16-level cell: one weight per cell, and a fault moves a
weight only to the neighbouring cluster. It is a design choice, not a fixed
rule. Fewer clusters mean fewer levels per cell and fewer faults, but coarser
weights. MaxNVM picked the cluster count per model (16 for LeNet-5 and VGG-12,
64 for VGG-16, 128 for ResNet-50).

## Where the codebook is stored

Not yet decided (open item from the 2 Nov meeting). Recommended:

* **Permanent copy:** in the MLC itself, in 2-level (single-bit) cells, which
  essentially never fault. It then survives power-off with the indices.
* **Working copy:** a small SRAM lookup table next to the systolic array (one
  per MLC bank in the distributed design), filled at power-up. The decode is a
  16-way selection in the same cycle as the index read.

The codebooks must be reliable: one wrong entry corrupts every weight in that
cluster. The current fault simulator already assumes this.

## Extra cells with one codebook per layer (current)

ResNet-18 has 11,172,032 clustered weights in 21 layers, so 11,172,032 index
cells. Its codebooks are 21 × 16 values × 16 bits = **5,376 bits: 5,376
2-level cells, 0.05% of the index cells** (0.1% with 32-bit values). A 2-level
cell takes the same area as a 16-level cell in the DAC 2018 estimate (8F² for
CTT), so cell counts compare area directly.

For Inkling 2 Small, one codebook per weight matrix (55,296 expert matrices,
192 attention matrices, 48 routers) is about 1.8 MB in total, against about
592 billion index cells. If its native NVFP4 format is kept instead of our
clustering, the per-block scales (8 bits per 16 weights) are about 37 GB and
need reliable storage too.

## Making the codebook more precise

| Knob | Extra cells | Effect |
| --- | --- | --- |
| Train the 16 values instead of using raw cluster centres | None | Already done in Rahim's codebook-retrained baselines (Steps 11–12) |
| More bits per value (16 → 32) | Negligible | Little help: the error comes from having only 16 values, not their precision |
| Smaller groups, each with its own codebook or scale | See below | The main accuracy lever |

Cost of finer groups for ResNet-18, as a share of the 11.17 M index cells
(16-bit codebook values, 8-bit scales):

| Option | Extra bits | In 2-level cells | In 4-level cells |
| --- | ---: | ---: | ---: |
| One codebook per layer (current) | 5,376 | 0.05% | 0.02% |
| Per layer + scale per 256 weights | 354,502 | 3.17% | 1.59% |
| Per layer + scale per 128 weights | 703,628 | 6.30% | 3.15% |
| One codebook per output channel (4,810 codebooks) | 1,231,360 | 11.02% | 5.51% |
| Per layer + scale per 64 weights | 1,401,880 | 12.55% | 6.27% |
| Per layer + scale per 16 weights (NVFP4-style) | 5,591,392 | 50.05% | 25.02% |

4-level cells halve the cost and are still essentially fault-free in the CTT
device model. The likely sweet spot is a codebook per output channel or a
scale per 128–256 weights: about **2–6% more cells** in 4-level cells.
Smaller groups approximate the weights better but eat into MLC's density
advantage.

Reproduce the table (architecture only, no checkpoint needed):

```sh
.venv/bin/python scripts/codebook_overhead.py --clusters 16 --value-bits 16 --scale-bits 8
```

## Not measured yet

The accuracy gain from finer codebooks has not been measured. The experiment:
cluster ResNet-18 per output channel (and with a scale per 128 or 256 weights),
then compare accuracy with faults, and the accuracy LoRA recovers, against the
current per-layer codebooks at the same fault rates. Finer codebooks may also
leave LoRA less to correct.
