"""Step 15c split: time the parts of one Inkling 2 fault task (CPU only, no GPU, no full checkpoint).

  --codes <slice.safetensors>   real layer-0 codes (scripts/fetch_inkling2_expert_slices.py --layers 0): per layer,
                                pattern generation, 9-check audit, checksums (+ pattern.json write and hash), the old
                                rebuild (regenerate + apply + decode) and the new 03b rebuild (+ regenerated per-layer
                                checksum verification), and a clean decode for reference. Model load and evaluation
                                cannot be measured without the checkpoint and a GPU.
  --tiny                        the whole region-all task on the tiny model (6 layers x 4 experts, synthetic codes, fake
                                tokenizer and sets, as in tests/test_inkling2_hpc_smoke.py), every stage including
                                model load and evaluation. Only shows the code path; its seconds do not scale.

  .venv-inkling/bin/python scripts/profile_inkling2_fault_task.py --codes results/inkling2/checkpoint_slices/layers00_experts.safetensors
  .venv-inkling/bin/python scripts/profile_inkling2_fault_task.py --tiny
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
import time
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

from fault_lora.evaluation import inkling2_hpc as H  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_patterns as P  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_tasks as T  # noqa: E402
from fault_lora.evaluation.inkling2_fault_audit import audit_pattern  # noqa: E402
from fault_lora.memory import inkling2_faults as ik  # noqa: E402
from fault_lora.memory import nvfp4_codes as nv  # noqa: E402

# real layer 0: the cheapest, a mid and the most fault-dense adjacent setting, and the densest CTT setting
REAL_TASKS = ({"mode": "adjacent", "setting": 0.01}, {"mode": "adjacent", "setting": 0.20},
              {"mode": "device", "setting": 1.29}, {"mode": "device", "setting": 1.76})


def peak_rss_gb():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1e9 if platform.system() == "Darwin" else 1e6)       # bytes on macOS, KiB on Linux


def timed(timings, key, fn, *args, **kwargs):
    started = time.monotonic()
    value = fn(*args, **kwargs)
    timings[key] = time.monotonic() - started
    return value


def checksum_stage(pattern, directory):
    """What 03a does after the audit: write pattern.json, per-layer checksums, digest, SHA-256 of the file."""
    H.write_json(directory / P.PATTERN_FILE, pattern)
    return P.layer_checksums(pattern), H.pattern_digest(pattern), H.sha256_file(directory / P.PATTERN_FILE)


def rebuild(source, pattern, layers, on_entry=None):
    """build_faulty_weights without a model: regenerate + apply + decode to bf16 for every tensor of the layers."""
    change = H.FaultChange(source)

    def hook(*args):
        change(*args)
        if on_entry is not None:
            on_entry(*args)

    for layer in layers:
        for which in ik.TENSORS:
            ik.faulty_decoded(source, pattern, layer, which, torch.bfloat16, hook)
    return change.summary()


def clean_decode(source, layers):
    for layer in layers:
        for which in ik.TENSORS:
            scale, amax, denominator = source.scales(layer, which)
            nv.decode_packed(source.packed(layer, which), scale, amax, denominator, torch.bfloat16)


def profile_real(codes, seed, skip_audit):
    from safetensors import safe_open

    rows = []
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
        source = ik.CodeSource(stack.enter_context(safe_open(str(codes), framework="pt")))
        layers = source.available_layers
        timings = {}
        timed(timings, "clean_decode_seconds", clean_decode, source, layers)
        rows.append({"task": "clean decode (reference)", "layers": layers, **timings})
        print(json.dumps(rows[-1]), flush=True)
        for setting in REAL_TASKS:
            t = dict(setting, region="nonlooped", seed=seed, index=-1)
            spec = P.task_fault_spec(t)
            timings = {}
            pattern = timed(timings, "pattern_seconds", ik.generate_pattern, source, spec, seed=seed, region="nonlooped", layers=layers)
            checksums, digest, _ = timed(timings, "checksum_and_write_seconds", checksum_stage, pattern, Path(tmp))
            timings["pattern_json_bytes"] = (Path(tmp) / P.PATTERN_FILE).stat().st_size
            timed(timings, "old_rebuild_seconds", rebuild, source, pattern, layers)
            verifier = P.RegeneratedLayerChecksums(pattern, checksums)
            timed(timings, "new_rebuild_with_verify_seconds", rebuild, source, pattern, layers, verifier)
            if verifier.verify() != checksums:
                raise AssertionError("regenerated checksums differ")
            timings["peak_rss_gb_before_audit"] = peak_rss_gb()
            if not skip_audit:
                checks = timed(timings, "audit_seconds", audit_pattern, source, pattern)
                timings["audit_passed"] = all(c["passed"] for c in checks.values())
                timings["peak_rss_gb_after_audit"] = peak_rss_gb()
            rows.append({"task": T.setting_label(t), "seed": seed, "layers": layers, "faults": pattern["totals"]["faults"],
                         "realized_fault_rate": pattern["totals"]["realized_fault_rate"], **timings})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def profile_tiny():
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
    from fault_lora.evaluation.inkling2_sst2 import label_token_ids
    from fault_lora.models.inkling2_tiny import build_tiny_inkling2
    from test_inkling2_hpc_smoke import WordTokenizer, fake_sets
    from test_inkling2_sst2_lora import tiny_code_source

    layers = tuple(range(6))
    source = tiny_code_source(build_tiny_inkling2(seed=0), layers)
    tokenizer, sets = WordTokenizer(), fake_sets()
    label_ids, _ = label_token_ids(tokenizer)
    rows = []
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
        stack.enter_context(mock.patch.object(ik, "FAULT_LAYERS", layers))
        stack.enter_context(mock.patch.dict(ik.REGIONS, {"all": layers, "looped": (2, 3), "nonlooped": (0, 1, 4, 5)}))
        for index in (0, 20, 25, 40):                      # adjacent p 0.0009 / 0.20, CTT 0 / 1.76 uA; region all, seed 0
            t = T.task(index)
            timings = {}
            pattern = timed(timings, "pattern_seconds", ik.generate_pattern, source, P.task_fault_spec(t), seed=t["seed"],
                            region="all", num_experts=4)
            checks = timed(timings, "audit_seconds", audit_pattern, source, pattern)
            checksums, _, _ = timed(timings, "checksum_and_write_seconds", checksum_stage, pattern, Path(tmp))

            def load():
                model = build_tiny_inkling2(seed=0)
                ik.write_expert_weights(model, source, layers)
                return model.eval().requires_grad_(False)
            model = timed(timings, "model_load_seconds", load)
            verifier = P.RegeneratedLayerChecksums(pattern, checksums)
            timed(timings, "rebuild_with_verify_seconds", H.build_faulty_weights, model, source, pattern, verifier)
            verifier.verify()
            timed(timings, "evaluate_seconds", H.evaluate, model, tokenizer, sets, list(T.TEST_SETS), "raw", label_ids,
                  tokenizer.pad_token_id, torch.device("cpu"))
            rows.append({"task": T.task_name(t), "audit_passed": all(c["passed"] for c in checks.values()),
                         "faults": pattern["totals"]["faults"], "cells": pattern["totals"]["cells"], **timings})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--codes", type=Path)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, help="torch.set_num_threads (default: torch's choice)")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--out", type=Path, help="write the rows as JSON here")
    args = parser.parse_args(argv)
    if bool(args.codes) == args.tiny:
        parser.error("give exactly one of --codes or --tiny")
    if args.threads:
        torch.set_num_threads(args.threads)
    machine = {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
               "torch": torch.__version__, "torch_threads": torch.get_num_threads()}
    print(json.dumps(machine), flush=True)
    rows = profile_tiny() if args.tiny else profile_real(args.codes, args.seed, args.skip_audit)
    if args.out:
        H.write_json(args.out, {"machine": machine, "rows": rows})


if __name__ == "__main__":
    main()
