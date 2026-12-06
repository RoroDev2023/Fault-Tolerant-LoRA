"""Step 15b: make (and optionally audit) one static fault pattern on Inkling 2 Mini's NVFP4 expert codes.

--region all (layers 0-19) | looped (6-17) | nonlooped (0-5, 18-19)
--mode adjacent --fault-probability P       Bernoulli P per cell, +/-1 50/50, boundaries inward (D3)
--mode device [--read-noise-ua X ...]       Akshath's CTT model (device_models.device_model), 16 levels

The codes come from checkpoint-format safetensors files (range-read slices or the full
checkpoint). With --only-available the region is restricted to the layers present.
Writes results/inkling2/patterns/<run-id>/pattern.json (recipe + per-record checksums),
summary.json, and with --audit audit.json.

  .venv-inkling/bin/python scripts/make_inkling2_fault_pattern.py --codes results/inkling2/checkpoint_slices/layers00_experts.safetensors \
      --region nonlooped --only-available --mode adjacent --fault-probability 0.01 --seed 1500 --audit
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from fault_lora.evaluation.inkling2_fault_audit import audit_pattern  # noqa: E402
from fault_lora.memory import inkling2_faults as ik  # noqa: E402
from fault_lora.memory.device_models import DEVICES, device_model  # noqa: E402


class MultiFile:
    def __init__(self, handles):
        self.handles = {}
        for handle in handles:
            for key in handle.keys():
                self.handles[key] = handle

    def keys(self):
        return self.handles.keys()

    def get_tensor(self, name):
        return self.handles[name].get_tensor(name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--codes", nargs="+", required=True, help="safetensors files with checkpoint-named expert tensors")
    parser.add_argument("--region", choices=sorted(ik.REGIONS), default="all")
    parser.add_argument("--only-available", action="store_true", help="restrict the region to the layers in --codes")
    parser.add_argument("--mode", choices=("adjacent", "device"), required=True)
    parser.add_argument("--fault-probability", type=float)
    parser.add_argument("--device", choices=DEVICES, default="ctt_maxnvm2019")
    parser.add_argument("--read-noise-ua", type=float, default=0.0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--z-threshold", type=float, default=5.0)
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    if args.mode == "adjacent":
        spec = ik.fault_spec("adjacent", probability=args.fault_probability)
        label = f"adj-p{args.fault_probability:g}"
    else:
        if args.fault_probability is not None:
            parser.error("--fault-probability is for --mode adjacent")
        spec = ik.fault_spec("device", model=device_model(args.device, 16, read_noise_ua=args.read_noise_ua))
        label = f"{args.device}-rn{args.read_noise_ua:g}ua"
    with ExitStack() as stack:
        source = ik.CodeSource(MultiFile([stack.enter_context(safe_open(str(p), framework="pt")) for p in args.codes]))
        layers = None
        if args.only_available:
            layers = [layer for layer in ik.REGIONS[args.region] if layer in source.available_layers]
        run_id = args.run_id or f"inkling2-codes-{args.region}{'-avail' if args.only_available else ''}-{label}-seed{args.seed}"
        out = PROJECT_ROOT / "results/inkling2/patterns" / run_id
        if out.exists():
            raise FileExistsError(f"{out} exists; choose a new --run-id")
        started = time.monotonic()
        pattern = ik.generate_pattern(source, spec, seed=args.seed, region=args.region, layers=layers)
        generation_seconds = time.monotonic() - started
        out.mkdir(parents=True)
        pattern["inputs"] = {"codes": [str(p) for p in args.codes], "only_available": args.only_available}
        (out / "pattern.json").write_text(json.dumps(pattern) + "\n")
        t = pattern["totals"]
        summary = {"run_id": run_id, "region": args.region, "layers": pattern["layers"], "spec": {k: v for k, v in spec.items() if k != "fault_model"},
                   "fault_model": spec.get("fault_model", {}).get("name"), "cells": t["cells"], "faults": t["faults"],
                   "realized_fault_rate": t["realized_fault_rate"], "expected_fault_rate": ik.expected_rate(spec, t["cells_per_level"]),
                   "value_changes": t["value_changes"], "zero_sign_flips": t["zero_sign_flips"], "up": t["up"], "down": t["down"],
                   "lower_boundary": t["lower_boundary"], "upper_boundary": t["upper_boundary"], "records": len(pattern["record_order"]),
                   "generation_seconds": generation_seconds, "pattern_json_bytes": (out / "pattern.json").stat().st_size,
                   "sparse_bytes_if_saved": t["faults"] * ik.SPARSE_BYTES_PER_FAULT, "torch_threads": torch.get_num_threads()}
        if args.audit:
            started = time.monotonic()
            checks = audit_pattern(source, pattern, z_threshold=args.z_threshold)
            summary["audit_seconds"] = time.monotonic() - started
            summary["audit"] = {name: item["passed"] for name, item in checks.items()}
            summary["audit_largest_abs_z"] = checks["per_level_rates_within_sampling_error"]["largest_abs_z"]
            (out / "audit.json").write_text(json.dumps(checks, indent=1) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
