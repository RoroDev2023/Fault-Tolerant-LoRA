"""Step 6-style audit for Inkling 2 code fault patterns (Step 15b).

The eight Step 6 checks (fault_checks.run_fault_checks), restated for packed NVFP4 codes and
regenerate-and-checksum storage, plus the per-level sampling check of the level audit
(level_fault_audit, reusing level_faults.per_level_z_scores):

1. source_integrity        every record's source fingerprint equals the pattern's
2. zero_fault_identity     a p = 0 pattern leaves the packed bytes and the decoded bf16 weights identical
3. saved_pattern           regenerated transitions match every stored checksum and count; an independent
                           oracle (unpack faulty vs clean bytes) finds exactly those cells, each one level
                           away, boundaries inward, nothing else changed
4. replay_without_accumulation   applying twice gives identical bytes; the source is unchanged
5. same_seed_reproducibility     a fresh generation with the same seed gives identical records
6. different_seed_valid_pattern  seed + 1 gives a valid, different pattern
7. all_cell_selection_and_boundaries   adjacent p = 1 selects every cell and exercises both boundaries
8. source_preservation     packed source bytes hash the same before and after
+  per_level_rates_within_sampling_error (and the total count)
"""

import hashlib
import math

import torch

from fault_lora.evaluation.fault_checks import require
from fault_lora.evaluation.level_fault_audit import MIN_EXPECTED_FOR_Z
from fault_lora.memory import inkling2_faults as ik
from fault_lora.memory import nvfp4_codes as nv
from fault_lora.memory.faults import encoding_fingerprint
from fault_lora.memory.level_faults import per_level_z_scores


def source_digest(source, layers):
    digest = hashlib.sha256()
    for layer in layers:
        for which in ik.TENSORS:
            for suffix in ("", "_scale", "_amax", "_outer_scale_denominator"):
                value = source.get(ik.checkpoint_name(layer, which, suffix)).contiguous()
                digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def oracle(source, pattern, layer, which):
    """Independent of faults.py: compare faulty and clean bytes directly."""
    clean = nv.codes_to_levels(nv.unpack(source.packed(layer, which))).long()
    faulty = nv.codes_to_levels(nv.unpack(ik.faulty_packed(source, pattern, layer, which))).long()
    changed = clean != faulty
    step = (faulty - clean)[changed]
    before = clean[changed]
    require(bool(torch.all(step.abs() == 1)), "A cell moved by more than one level")
    require(not bool(torch.any((before == 0) & (step < 0))) and not bool(torch.any((before == nv.NUM_LEVELS - 1) & (step > 0))),
            "A boundary cell moved outward")
    experts = changed.reshape(changed.shape[0], -1).sum(dim=1)
    return int(changed.sum()), experts


def audit_pattern(source, pattern, *, z_threshold=5.0, decode=None):
    """Raise on any failure; return the checks."""
    checks = {}
    layers = pattern["layers"]
    spec = ik.pattern_spec(pattern)
    digest = source_digest(source, layers)
    for name in pattern["record_order"]:
        layer, which, expert = ik.parse_record_name(name)
        encoding = ik.single_record_encoding(name, ik.code_record(source.expert_codes(layer, which, expert)))
        require(encoding_fingerprint(encoding) == pattern["records"][name]["source_fingerprint"], f"Source codes changed: {name}")
    checks["source_integrity"] = {"passed": True, "records": len(pattern["record_order"]), "source_sha256": digest}

    zero = ik.generate_pattern(source, ik.fault_spec("adjacent", probability=0.0), seed=pattern["seed"], region=pattern["region"],
                               layers=layers, num_experts=pattern["num_experts"])
    require(zero["totals"]["faults"] == 0, "Zero pattern selected cells")
    for layer in layers:
        for which in ik.TENSORS:
            require(torch.equal(ik.faulty_packed(source, zero, layer, which), source.packed(layer, which)), "Zero pattern changed bytes")
            scale, amax, denominator = source.scales(layer, which)
            clean = nv.decode_packed(source.packed(layer, which), scale, amax, denominator, decode=decode)
            faulty = nv.decode_packed(ik.faulty_packed(source, zero, layer, which), scale, amax, denominator, decode=decode)
            require(torch.equal(clean.view(torch.int16), faulty.view(torch.int16)), "Zero pattern changed decoded weights")
    checks["zero_fault_identity"] = {"passed": True, "packed_and_decoded_bf16_identical": True, "decode": nv.check_decode(decode)}

    oracle_faults = 0
    for layer in layers:
        for which in ik.TENSORS:
            count, per_expert = oracle(source, pattern, layer, which)
            oracle_faults += count
            for expert in range(pattern["num_experts"]):
                stored = pattern["records"][ik.record_name(layer, which, expert)]
                # -0 <-> +0 flips change the code, so the oracle sees them (their decoded value does not change)
                require(int(per_expert[expert]) == stored["faults"], f"Oracle count differs for {layer}/{which}/{expert}")
    require(oracle_faults == pattern["totals"]["faults"], "Oracle total differs from the stored total")
    checks["saved_pattern"] = {"passed": True, "storage": pattern["storage"], "all_checksums_match": True, "oracle_faults": oracle_faults,
                               "only_plus_minus_one_level": True, "boundaries_move_inward": True, "scales_and_other_tensors_untouched": True}

    first = {(l, w): ik.faulty_packed(source, pattern, l, w) for l in layers for w in ik.TENSORS}
    for (l, w), value in first.items():
        require(torch.equal(ik.faulty_packed(source, pattern, l, w), value), "Repeated application differs")
    require(source_digest(source, layers) == digest, "Source changed during replay")
    checks["replay_without_accumulation"] = {"passed": True}
    del first

    again = ik.generate_pattern(source, spec, seed=pattern["seed"], region=pattern["region"], layers=layers, num_experts=pattern["num_experts"])
    require(again["records"] == pattern["records"], "Same seed did not reproduce the records")
    checks["same_seed_reproducibility"] = {"passed": True, "seed": pattern["seed"]}

    alternate_seed = (pattern["seed"] + 1) % 2**32
    alternate = ik.generate_pattern(source, spec, seed=alternate_seed, region=pattern["region"], layers=layers, num_experts=pattern["num_experts"])
    differs = any(alternate["records"][n]["transitions_sha256"] != pattern["records"][n]["transitions_sha256"] for n in pattern["record_order"])
    mean, _ = ik.expected_faults(pattern)
    if mean >= 1:
        require(differs, "A different seed reproduced the pattern")
    checks["different_seed_valid_pattern"] = {"passed": True, "seed": alternate_seed, "differs": differs, "faults": alternate["totals"]["faults"]}

    full = ik.generate_pattern(source, ik.fault_spec("adjacent", probability=1.0), seed=pattern["seed"], region=pattern["region"],
                               layers=layers, num_experts=pattern["num_experts"])
    t = full["totals"]
    require(t["faults"] == t["cells"], "p = 1 omitted cells")
    require(t["lower_boundary"] > 0 and t["upper_boundary"] > 0, "p = 1 did not exercise both boundaries")
    checks["all_cell_selection_and_boundaries"] = {"passed": True, "cells": t["cells"], "lower_boundary": t["lower_boundary"],
                                                   "upper_boundary": t["upper_boundary"]}

    require(source_digest(source, layers) == digest, "Source changed during the audit")
    checks["source_preservation"] = {"passed": True}

    rows = per_level_z_scores({"per_level": ik.level_rows(pattern)})
    require(not any(row["impossible_event_occurred"] for row in rows), "A zero-probability transition occurred")
    for row in rows:
        if row["z"] is not None and row["expected"] < MIN_EXPECTED_FOR_Z:
            limit = row["expected"] + z_threshold * math.sqrt(row["expected"]) + z_threshold
            require(row["count"] <= limit, f"Level {row['level']} {row['direction']}: {row['count']} > {limit:.1f}")
    tested = [abs(row["z"]) for row in rows if row["z"] is not None and row["expected"] >= MIN_EXPECTED_FOR_Z]
    largest = max(tested, default=0.0)
    require(largest <= z_threshold, f"Per-level rate outside sampling error (|z| = {largest:.2f})")
    mean, sd = ik.expected_faults(pattern)
    total_z = (pattern["totals"]["faults"] - mean) / sd if sd > 0 else 0.0
    require(abs(total_z) <= z_threshold, "Total count outside sampling error")
    checks["per_level_rates_within_sampling_error"] = {"passed": True, "z_threshold": z_threshold, "largest_abs_z": largest, "total_z": total_z,
                                                       "per_level": rows}
    return checks
