"""Level-dependent static adjacent-level faults and design-time cluster-to-level mappings (Steps 13b, 14a).

Since the device-model merge these are thin wrappers over the one shared path:

* per-level probabilities: ``fault_lora.memory.device_models.LevelFaultModel``
  (``gaussian_level_probabilities`` builds the Step 13a ``gaussian_window`` model);
* sampling: ``faults.generate_device_fault_pattern`` (one float64 uniform per
  cell: down if u < p_down, up if p_down <= u < p_down + p_up), writing the
  ``static_adjacent_physical_levels_device_v1`` kind;
* validation and decoding: ``faults.summarize_fault_pattern`` / ``apply_fault_pattern``;
* mappings: ``clustering.with_level_order`` + ``most_common_at_level0``.

Step 13b patterns of the legacy kind ``static_level_dependent_adjacent_levels_v1``
stay readable; they were sampled by the same rule, so the same model and seed
reproduce their transitions exactly.
"""

import math

import torch

from fault_lora.memory.clustering import most_common_at_level0, physical_levels, validate_record, with_level_order
from fault_lora.memory.device_models import LevelFaultModel, device_model
from fault_lora.memory.faults import DEVICE_KIND, LEGACY_LEVEL_KIND, apply_fault_pattern, generate_device_fault_pattern, pattern_fault_model, summarize_fault_pattern


KIND = LEGACY_LEVEL_KIND   # Step 13b saved patterns (read-only)
LEVEL_KINDS = (DEVICE_KIND, LEGACY_LEVEL_KIND)
MAPPINGS = ("sorted", "frequent-at-0")


def gaussian_level_probabilities(sigma_over_window, num_levels=16, *, level0_safe=False):
    """Per-level down/up read-error probabilities from the Step 13a Gaussian model (a JSON-ready dict)."""
    bits = round(math.log2(num_levels))
    if 2 ** bits != num_levels:
        raise ValueError("num_levels must be a power of two")
    model = device_model("gaussian_window", num_levels, sigma_over_window=sigma_over_window, level0_safe=level0_safe)
    return {"down": list(model.p_down), "up": list(model.p_up), "model": "gaussian", "sigma_over_window": sigma_over_window,
            "level0_safe": level0_safe, "num_levels": num_levels}


def as_level_fault_model(probabilities):
    """A LevelFaultModel from a model, a gaussian_level_probabilities dict, or a plain {"down", "up"} table."""
    if isinstance(probabilities, LevelFaultModel):
        probabilities.validate()
        return probabilities
    down, up = tuple(float(v) for v in probabilities["down"]), tuple(float(v) for v in probabilities["up"])
    if probabilities.get("model") == "gaussian":
        model = device_model("gaussian_window", len(down), sigma_over_window=probabilities["sigma_over_window"], level0_safe=probabilities.get("level0_safe", False))
        if (model.p_down, model.p_up) != (down, up):
            raise ValueError("Gaussian probabilities differ from the model they name")
        return model
    model = LevelFaultModel(probabilities.get("name", f"table_{len(down)}lvl"), down, up,
                            {key: value for key, value in probabilities.items() if key not in ("down", "up", "name")})
    model.validate()
    return model


def validate_level_probabilities(down, up):
    as_level_fault_model({"down": down, "up": up})


def generate_level_fault_pattern(encoding, probabilities, *, seed, tensor_names=None):
    """Sample one static pattern (device kind); every selected tensor must store the model's level count."""
    model = as_level_fault_model(probabilities)
    records = encoding["clustered_tensors"]
    for name in (records if tensor_names is None else tensor_names):
        if name in records and records[name]["codebook"].numel() != model.num_levels:
            raise ValueError(f"{name} has {records[name]['codebook'].numel()} levels, probabilities list {model.num_levels}")
    return generate_device_fault_pattern(encoding, model, seed=seed, tensor_names=tensor_names)


def summarize_level_fault_pattern(encoding, pattern):
    """Validate a level-dependent pattern (device or legacy kind) through the shared validator; counts per tensor and per source level."""
    if pattern.get("format_version") != 1 or pattern.get("kind") not in LEVEL_KINDS:
        raise ValueError("Unsupported level fault pattern format")
    summarize_fault_pattern(encoding, pattern)
    model = pattern_fault_model(pattern)
    down, up = list(model.p_down), list(model.p_up)
    k = len(down)
    records = encoding["clustered_tensors"]
    level_cells, level_down, level_up = torch.zeros(k, dtype=torch.long), torch.zeros(k, dtype=torch.long), torch.zeros(k, dtype=torch.long)
    totals = {"eligible_cells": 0, "actual_corrupted_cells": 0, "decoded_weight_changes": 0, "upward_transitions": 0, "downward_transitions": 0}
    layers = {}
    for name in pattern["tensor_order"]:
        record, entry = records[name], pattern["tensors"][name]
        if record["codebook"].numel() != k:
            raise ValueError(f"Pattern storage layout differs: {name}")
        original = physical_levels(record).reshape(-1)
        before, after = entry["before_levels"], entry["after_levels"]
        downs, ups = before[after < before].long(), before[after > before].long()
        old_weights = record["codebook"][record["level_to_index"][before.long()]]
        new_weights = record["codebook"][record["level_to_index"][after.long()]]
        level_cells += torch.bincount(original.long(), minlength=k)
        level_down += torch.bincount(downs, minlength=k)
        level_up += torch.bincount(ups, minlength=k)
        layer = {"eligible_cells": original.numel(), "actual_corrupted_cells": entry["positions"].numel(),
                 "decoded_weight_changes": int((old_weights != new_weights).sum().item()),
                 "upward_transitions": ups.numel(), "downward_transitions": downs.numel()}
        layer["realized_fault_rate"] = layer["actual_corrupted_cells"] / layer["eligible_cells"]
        layers[name] = layer
        for key in totals:
            totals[key] += layer[key]
    cells = level_cells.tolist()
    expected = sum(c * (d + u) for c, d, u in zip(cells, down, up))
    return {**totals, "expected_corrupted_cells": expected,
            "requested_average_fault_probability": expected / totals["eligible_cells"],
            "realized_fault_rate": totals["actual_corrupted_cells"] / totals["eligible_cells"],
            "per_level": {"cells": cells, "down_transitions": level_down.tolist(), "up_transitions": level_up.tolist(),
                          "requested_down": down, "requested_up": up},
            "rate_denominator": "selected clustered tensors; one scalar index per cell", "layers": layers}


def apply_level_fault_pattern(encoding, pattern):
    """Independent dense state read through the saved static pattern (shared decoding); inputs are not modified."""
    summarize_level_fault_pattern(encoding, pattern)
    return apply_fault_pattern(encoding, pattern)


def per_level_z_scores(summary):
    """Binomial z-score of realized vs requested transitions, per level and direction (None when n p (1 - p) = 0)."""
    rows = []
    level = summary["per_level"]
    for index, cells in enumerate(level["cells"]):
        for direction, key in (("down", "down_transitions"), ("up", "up_transitions")):
            p, count = level[f"requested_{direction}"][index], level[key][index]
            variance = cells * p * (1 - p)
            rows.append({"level": index, "direction": direction, "cells": cells, "requested": p, "count": count, "expected": cells * p,
                         "realized": count / cells if cells else None, "z": (count - cells * p) / math.sqrt(variance) if variance > 0 else None,
                         "impossible_event_occurred": variance == 0 and count != cells * p})
    return rows


def frequent_at_zero_mapping(record):
    """Most frequent index on level 0, the others in their current level order (clustering.most_common_at_level0)."""
    validate_record(record)
    k = record["codebook"].numel()
    counts = torch.bincount(record["indices"].reshape(-1).long(), minlength=k)
    remapped = with_level_order(record, most_common_at_level0(record))
    return remapped["index_to_level"], remapped["level_to_index"], int(remapped["level_to_index"][0]), counts


def remap_encoding(encoding, mapping):
    """Copy of the encoding with a design-time index-to-level mapping; indices and codebooks unchanged."""
    if mapping not in MAPPINGS:
        raise ValueError(f"mapping must be one of {MAPPINGS}")
    remapped = dict(encoding)
    remapped["clustered_tensors"] = {}
    for name, record in encoding["clustered_tensors"].items():
        order = range(record["codebook"].numel()) if mapping == "sorted" else most_common_at_level0(record)
        remapped["clustered_tensors"][name] = with_level_order(record, order)
    remapped["physical_mapping"] = {"sorted": "identity: level = index of the sorted codebook (level 0 = most negative cluster)",
                                    "frequent-at-0": "per tensor: most frequent cluster on level 0, remaining clusters in sorted order on levels 1-15"}[mapping]
    return remapped


def mapping_report(encoding, remapped):
    """Per tensor: share of cells on level 0 under each mapping and the level-1-to-0 jump vs sorted neighbor gaps."""
    rows = []
    for name in sorted(encoding["clustered_tensors"]):
        record, other = encoding["clustered_tensors"][name], remapped["clustered_tensors"][name]
        codebook = record["codebook"].double()
        counts = torch.bincount(record["indices"].reshape(-1).long(), minlength=codebook.numel())
        total = counts.sum().item()
        gaps = codebook[1:] - codebook[:-1]
        frequent = int(other["level_to_index"][0].item())
        level1_index = int(other["level_to_index"][1].item())
        rows.append({"tensor": name, "cells": total, "frequent_index": frequent, "frequent_value": codebook[frequent].item(),
                     "sorted_level0_share": counts[int(record["level_to_index"][0])].item() / total,
                     "frequent_level0_share": counts[frequent].item() / total,
                     "level1_index_under_frequent": level1_index, "level1_share_under_frequent": counts[level1_index].item() / total,
                     "jump_level1_to_0_frequent": abs(codebook[frequent] - codebook[level1_index]).item(),
                     "sorted_median_neighbor_gap": gaps.median().item(), "sorted_mean_neighbor_gap": gaps.mean().item(),
                     "sorted_level1_to_0_gap": (codebook[1] - codebook[0]).item(),
                     "jump_over_median_gap": abs(codebook[frequent] - codebook[level1_index]).item() / gaps.median().item(),
                     "frequent_levels_from_sorted_edge": frequent})
    return rows
