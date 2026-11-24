"""Step 6-style audit for level-dependent fault patterns (device kind and the legacy Step 13b kind).

Generalized from the Step 13b audit; used for every new level-dependent pattern.
The Step 6 audit (fault_checks.run_fault_checks) stays frozen for uniform patterns.
"""

import math

from fault_lora.evaluation.fault_checks import inspect_transitions, patterns_equal, require
from fault_lora.memory.faults import generate_device_fault_pattern, pattern_fault_model
from fault_lora.memory.level_faults import per_level_z_scores, summarize_level_fault_pattern

# Below this expected count a z-score is not meaningful (e.g. CTT L0 at ~1e-13);
# the count must then stay within expected + z * sqrt(expected) + z.
MIN_EXPECTED_FOR_Z = 5.0


def audit_level_pattern(encoding, other_encoding, pattern, saved, state, *, z_threshold):
    """Raise on any failure; return (per-level summary, checks)."""
    checks = {}
    model = pattern_fault_model(pattern)
    require(model is not None, "Not a level-dependent pattern")
    regenerated = generate_device_fault_pattern(encoding, model, seed=pattern["seed"], tensor_names=pattern["tensor_order"])
    require(patterns_equal(pattern, regenerated), "Seeded regeneration differs")
    checks["seeded_regeneration_identical"] = True
    require(patterns_equal(pattern, saved) and {k: v for k, v in pattern.items() if k != "tensors"} == {k: v for k, v in saved.items() if k != "tensors"},
            "Saved pattern differs from the generated one")
    checks["saved_round_trip_identical"] = True
    summary = summarize_level_fault_pattern(encoding, pattern)
    oracle = inspect_transitions(encoding, pattern, state)
    require(oracle["actual_corrupted_cells"] == summary["actual_corrupted_cells"] and oracle["decoded_weight_changes"] == summary["decoded_weight_changes"],
            "Independent decoding counts differ")
    checks["independent_decoding_oracle"] = {"passed": True, "only_plus_minus_one_transitions": True, "boundaries_move_inward": True,
                                             "unselected_and_reliable_state_unchanged": True, "state_tensors_checked": oracle["all_state_tensors_checked"]}
    level0 = sum(int((entry["before_levels"] == 0).sum().item()) for entry in pattern["tensors"].values())
    if model.p_down[0] == 0 and model.p_up[0] == 0:
        require(level0 == 0, "A protected level-0 cell faulted")
        checks["protected_level0_never_faults"] = {"passed": True, "level0_cells": summary["per_level"]["cells"][0]}
    else:
        checks["level0_transitions"] = {"count": level0, "expected": summary["per_level"]["cells"][0] * (model.p_down[0] + model.p_up[0])}
    rows = per_level_z_scores(summary)
    require(not any(row["impossible_event_occurred"] for row in rows), "A zero-probability transition occurred")
    for row in rows:
        if row["z"] is not None and row["expected"] < MIN_EXPECTED_FOR_Z:
            limit = row["expected"] + z_threshold * math.sqrt(row["expected"]) + z_threshold
            require(row["count"] <= limit, f"Level {row['level']} {row['direction']}: {row['count']} transitions, at most {limit:.1f} allowed")
    tested = [abs(row["z"]) for row in rows if row["z"] is not None and row["expected"] >= MIN_EXPECTED_FOR_Z]
    largest = max(tested, default=0.0)
    require(largest <= z_threshold, f"Per-level realized rate outside sampling error (|z| = {largest:.2f})")
    level = summary["per_level"]
    total_variance = sum(c * (d + u) * (1 - d - u) for c, d, u in zip(level["cells"], level["requested_down"], level["requested_up"]))
    total_z = (summary["actual_corrupted_cells"] - summary["expected_corrupted_cells"]) / math.sqrt(total_variance) if total_variance > 0 else 0.0
    require(abs(total_z) <= z_threshold, "Total realized count outside sampling error")
    checks["per_level_rates_within_sampling_error"] = {"passed": True, "z_threshold": z_threshold, "largest_abs_z": largest, "total_z": total_z,
                                                       "small_count_rule": f"expected < {MIN_EXPECTED_FOR_Z}: count <= expected + z*sqrt(expected) + z",
                                                       "per_level": rows}
    try:
        summarize_level_fault_pattern(other_encoding, pattern)
        rejected = False
    except ValueError:
        rejected = True
    require(rejected, "Pattern was accepted by the other mapping's encoding")
    checks["bound_to_its_mapping"] = True
    return summary, checks
