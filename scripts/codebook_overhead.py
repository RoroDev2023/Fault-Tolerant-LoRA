"""Codebook storage overhead for clustered ResNet-18 weights; builds the architecture only, reads no checkpoint."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fault_lora.memory.clustering import eligible_weight_names
from fault_lora.models.resnet import build_resnet18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=int, default=16, help="codebook entries per codebook (k)")
    parser.add_argument("--value-bits", type=int, default=16, help="bits per codebook value")
    parser.add_argument("--scale-bits", type=int, default=8, help="bits per group scale")
    args = parser.parse_args()

    model = build_resnet18(num_classes=10, pretrained=False)
    state = model.state_dict()
    names = eligible_weight_names(model)
    weights = sum(state[name].numel() for name in names)
    channels = sum(state[name].shape[0] for name in names)
    index_bits = (args.clusters - 1).bit_length()
    # One index per cell: a 2^index_bits-level cell stores exactly one index.
    index_cells = weights
    codebook_bits = args.clusters * args.value_bits

    options = [("One codebook per layer (current)", len(names) * codebook_bits)]
    for group in (256, 128, 64, 16):
        options.append((f"Per layer + {args.scale_bits}-bit scale per {group} weights",
                        len(names) * codebook_bits + weights / group * args.scale_bits))
    options.append((f"One codebook per output channel ({channels:,} codebooks)", channels * codebook_bits))
    options.sort(key=lambda option: option[1])

    print(f"ResNet-18: {weights:,} clustered weights in {len(names)} layers, {channels:,} output channels")
    print(f"k={args.clusters}: {index_bits}-bit index, one {2 ** index_bits}-level cell per weight -> {index_cells:,} index cells")
    print(f"codebook values {args.value_bits}-bit; extra bits stored in 2-level cells (1 bit) or 4-level cells (2 bits)\n")
    print(f"{'option':58s} {'extra bits':>12s} {'2-level cells':>14s} {'4-level cells':>14s}")
    for name, bits in options:
        print(f"{name:58s} {bits:>12,.0f} {100 * bits / index_cells:>13.2f}% {100 * bits / 2 / index_cells:>13.2f}%")


if __name__ == "__main__":
    main()
