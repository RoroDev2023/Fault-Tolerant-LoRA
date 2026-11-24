"""Saved adjacent-physical-level faults, independent of model/data evaluation.

Two pattern kinds share one sparse-transition format:

* ``static_adjacent_physical_levels_v1``: every cell faults with one
  probability; interior directions are equiprobable. An experimental
  simplification, not a calibrated eNVM model.
* ``static_adjacent_physical_levels_device_v1``: each cell's chance of being
  read one level down or up depends on the level it stores, taken from a
  ``LevelFaultModel`` (see ``fault_lora.memory.device_models``). This is the one
  kind written for every new level-dependent pattern.
* ``static_level_dependent_adjacent_levels_v1`` (legacy, read-only): Step 13b
  patterns, sampled by the same rule; their saved per-level probabilities are
  read as a ``LevelFaultModel``.

Applying a pattern always starts from its baseline.
"""

import hashlib
import json
import math
from numbers import Real

import torch

from fault_lora.memory.clustering import decode_layer, decode_state, physical_levels, validate_record
from fault_lora.memory.device_models import LevelFaultModel


KIND = "static_adjacent_physical_levels_v1"
DEVICE_KIND = "static_adjacent_physical_levels_device_v1"
LEGACY_LEVEL_KIND = "static_level_dependent_adjacent_levels_v1"


def pattern_fault_model(pattern):
    """The LevelFaultModel of a level-dependent pattern (device or legacy Step 13b kind); None for uniform."""
    if pattern["kind"] == DEVICE_KIND:
        return LevelFaultModel.from_dict(pattern["fault_model"])
    if pattern["kind"] == LEGACY_LEVEL_KIND:
        settings = pattern["probability_model"]
        model = LevelFaultModel(f"legacy_step13b_{settings.get('model', 'gaussian')}", tuple(float(v) for v in pattern["level_down_probabilities"]),
                                tuple(float(v) for v in pattern["level_up_probabilities"]), dict(settings))
        model.validate()
        return model
    return None


def validate_parameters(probability, seed):
    if isinstance(probability, bool) or not isinstance(probability, Real) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("fault_probability must be finite and between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def encoding_fingerprint(encoding):
    """Hash semantic storage content, independent of torch archive layout."""
    if encoding["format_version"] != 1:
        raise ValueError("Unsupported clustered representation format")
    records, untouched = encoding["clustered_tensors"], encoding["untouched_state"]
    if set(records) & set(untouched):
        raise ValueError("A tensor cannot be both clustered and untouched")
    digest = hashlib.sha256(b"fault_lora.clustered_encoding.v1\n")

    def add_tensor(name, value):
        if value.device.type != "cpu":
            raise ValueError("Saved storage tensors must be on CPU")
        descriptor = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(descriptor).to_bytes(8, "little"))
        digest.update(descriptor)
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())

    for name in sorted(records):
        record = records[name]
        validate_record(record)
        for key in ("codebook", "indices", "index_to_level", "level_to_index"):
            add_tensor(f"clustered/{name}/{key}", record[key])
    for name in sorted(untouched):
        add_tensor(f"untouched/{name}", untouched[name])
    return digest.hexdigest()


def generate_fault_pattern(encoding, fault_probability, *, seed=42, tensor_names=None):
    """Sample Bernoulli-selected cells and persist exact sparse transitions.

    K=1 tensors have no neighboring state and are excluded from the denominator.
    Interior directions are equiprobable; selected boundary cells move inward.
    """
    validate_parameters(fault_probability, seed)
    fingerprint = encoding_fingerprint(encoding)
    records = encoding["clustered_tensors"]
    names = _select_names(records, tensor_names)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tensors = {}
    for name in names:
        record = records[name]
        k = record["codebook"].numel()
        original = physical_levels(record).reshape(-1)
        positions = torch.empty(0, dtype=torch.int64)
        if k > 1:
            positions = (torch.rand(original.numel(), generator=generator, dtype=torch.float64) < fault_probability).nonzero().flatten()
        before = original[positions].clone()
        steps = torch.randint(0, 2, (positions.numel(),), generator=generator, dtype=torch.int16) * 2 - 1
        steps[before == 0] = 1
        steps[before == k - 1] = -1
        after = (before.to(torch.int16) + steps).to(torch.uint8)
        tensors[name] = {"shape": list(record["shape"]), "num_levels": k,
                         "positions": positions, "before_levels": before, "after_levels": after}
    return {
        "format_version": 1, "kind": KIND, "source_fingerprint": fingerprint,
        "fault_probability": float(fault_probability), "seed": seed,
        "tensor_order": names, "tensors": tensors,
        "sampling": "CPU torch.Generator; sorted tensor names; float64 rand < p per cell, then randint directions per selected cell",
        "torch_version": str(torch.__version__),
        "cell_representation": "one cell per saved index; physical states 0 through K-1; saved inverse mappings used for decoding",
        "interior_up_probability_given_selected": 0.5,
        "boundary_behavior": "selected level 0 moves to 1; selected level K-1 moves to K-2; K=1 tensors excluded",
        "static": True,
        "assumptions": "uniform cell selection; reliable codebooks, mappings, biases, and normalization state; no hardware calibration",
    }


def _select_names(records, tensor_names):
    names = sorted(records if tensor_names is None else tensor_names)
    if not names or len(names) != len(set(names)) or not set(names) <= set(records):
        raise ValueError("Select a nonempty, unique subset of clustered tensor names")
    return names


def generate_device_fault_pattern(encoding, model, *, seed=42, tensor_names=None):
    """Sample level-dependent static faults and persist exact sparse transitions.

    Each cell draws one float64 uniform u: it moves down one level if
    u < p_down[level], up one level if p_down[level] <= u < p_down[level] + p_up[level],
    and otherwise keeps its level. Every selected tensor with K > 1 must have
    K == model.num_levels; K=1 tensors are excluded as in the uniform model.
    """
    if not isinstance(model, LevelFaultModel):
        raise TypeError("model must be a LevelFaultModel")
    model.validate()
    validate_parameters(0.0, seed)
    fingerprint = encoding_fingerprint(encoding)
    records = encoding["clustered_tensors"]
    names = _select_names(records, tensor_names)
    p_down = torch.tensor(model.p_down, dtype=torch.float64)
    p_any = p_down + torch.tensor(model.p_up, dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tensors = {}
    for name in names:
        record = records[name]
        k = record["codebook"].numel()
        if k > 1 and k != model.num_levels:
            raise ValueError(f"{name} stores {k} levels per cell but the fault model has {model.num_levels}")
        original = physical_levels(record).reshape(-1)
        positions = torch.empty(0, dtype=torch.int64)
        steps = torch.empty(0, dtype=torch.int16)
        if k > 1:
            u = torch.rand(original.numel(), generator=generator, dtype=torch.float64)
            levels = original.long()
            down = u < p_down[levels]
            up = ~down & (u < p_any[levels])
            positions = (down | up).nonzero().flatten()
            steps = torch.where(up[positions], 1, -1).to(torch.int16)
        before = original[positions].clone()
        after = (before.to(torch.int16) + steps).to(torch.uint8)
        tensors[name] = {"shape": list(record["shape"]), "num_levels": k,
                         "positions": positions, "before_levels": before, "after_levels": after}
    return {
        "format_version": 1, "kind": DEVICE_KIND, "source_fingerprint": fingerprint,
        "fault_model": model.to_dict(), "seed": seed,
        "tensor_order": names, "tensors": tensors,
        "sampling": "CPU torch.Generator; sorted tensor names; one float64 rand per cell compared with the stored level's p_down and p_down + p_up",
        "torch_version": str(torch.__version__),
        "cell_representation": "one cell per saved index; physical states 0 through K-1; saved inverse mappings used for decoding",
        "boundary_behavior": "level 0 cannot move down and level K-1 cannot move up (zero probability in the model); K=1 tensors excluded",
        "static": True,
        "assumptions": "level-dependent cell spread from the fault model; reliable codebooks, mappings, biases, and normalization state",
    }


def summarize_fault_pattern(encoding, pattern):
    """Validate exact transitions and compute counts from the saved pattern."""
    if pattern["format_version"] != 1 or pattern["kind"] not in (KIND, DEVICE_KIND, LEGACY_LEVEL_KIND):
        raise ValueError("Unsupported fault pattern format")
    model = None
    if pattern["kind"] == KIND:
        validate_parameters(pattern["fault_probability"], pattern["seed"])
    else:
        validate_parameters(0.0, pattern["seed"])
        model = pattern_fault_model(pattern)
    if pattern["source_fingerprint"] != encoding_fingerprint(encoding):
        raise ValueError("Pattern belongs to a different uncorrupted encoding")
    names = pattern["tensor_order"]
    records = encoding["clustered_tensors"]
    if not names or names != sorted(set(names)) or set(names) != set(pattern["tensors"]) or not set(names) <= set(records):
        raise ValueError("Invalid pattern tensor scope/order")
    layers = {}
    totals = {key: 0 for key in ("eligible_cells", "actual_corrupted_cells", "decoded_weight_changes", "upward_transitions", "downward_transitions", "lower_boundary_transitions", "upper_boundary_transitions")}
    for name in names:
        record, entry = records[name], pattern["tensors"][name]
        k = record["codebook"].numel()
        original = physical_levels(record).reshape(-1)
        positions, before, after = entry["positions"], entry["before_levels"], entry["after_levels"]
        if entry["shape"] != record["shape"] or entry["num_levels"] != k:
            raise ValueError(f"Pattern storage layout differs: {name}")
        if any(value.device.type != "cpu" or value.ndim != 1 for value in (positions, before, after)) or positions.dtype != torch.int64 or before.dtype != torch.uint8 or after.dtype != torch.uint8:
            raise ValueError(f"Invalid sparse transition tensors: {name}")
        if not positions.shape == before.shape == after.shape:
            raise ValueError(f"Transition lengths differ: {name}")
        if positions.numel():
            if positions[0].item() < 0 or positions[-1].item() >= original.numel() or not torch.all(positions[1:] > positions[:-1]):
                raise ValueError(f"Positions must be sorted, unique, and in range: {name}")
            if k < 2 or before.max().item() >= k or after.max().item() >= k or not torch.all((after.to(torch.int16) - before.to(torch.int16)).abs() == 1):
                raise ValueError(f"Invalid adjacent-level transition: {name}")
            if not torch.equal(original[positions], before):
                raise ValueError(f"Stored original levels differ from baseline: {name}")
        if model is not None and k > 1:
            if k != model.num_levels:
                raise ValueError(f"Pattern fault model level count differs from storage: {name}")
            if positions.numel():
                moved_up = after > before
                allowed = torch.where(moved_up, torch.tensor(model.p_up, dtype=torch.float64)[before.long()],
                                      torch.tensor(model.p_down, dtype=torch.float64)[before.long()])
                if not torch.all(allowed > 0):
                    raise ValueError(f"Transition has zero probability under the saved fault model: {name}")
        old_weights = record["codebook"][record["level_to_index"][before.long()]]
        new_weights = record["codebook"][record["level_to_index"][after.long()]]
        layer = {
            "shape": list(record["shape"]), "num_levels": k, "stored_cells": original.numel(),
            "eligible_cells": original.numel() if k > 1 else 0,
            "exclusion_reason": "no adjacent state (K=1)" if k == 1 else None,
            "actual_corrupted_cells": positions.numel(),
            "decoded_weight_changes": int((old_weights != new_weights).sum().item()),
            "upward_transitions": int((after > before).sum().item()),
            "downward_transitions": int((after < before).sum().item()),
            "lower_boundary_transitions": int((before == 0).sum().item()),
            "upper_boundary_transitions": int((before == k - 1).sum().item()),
            "selected_source_level_histogram": torch.bincount(before.long(), minlength=k).tolist(),
            "destination_level_histogram": torch.bincount(after.long(), minlength=k).tolist(),
        }
        layer["realized_fault_rate"] = positions.numel() / layer["eligible_cells"] if layer["eligible_cells"] else 0.0
        if model is not None:   # uniform summaries stay identical to earlier saved counts
            stored = torch.bincount(original.long(), minlength=k).double()
            layer["expected_corrupted_cells"] = float((stored * torch.tensor(model.fault_probability, dtype=torch.float64)).sum()) if k > 1 else 0.0
        layers[name] = layer
        for key in totals:
            totals[key] += layer[key]
    if model is None:
        expected = totals["eligible_cells"] * pattern["fault_probability"]
    else:
        expected = sum(layer["expected_corrupted_cells"] for layer in layers.values())
    summary = {**totals,
               "requested_fault_probability": pattern["fault_probability"] if model is None else (expected / totals["eligible_cells"] if totals["eligible_cells"] else 0.0),
               "expected_corrupted_cells": expected,
               "realized_fault_rate": totals["actual_corrupted_cells"] / totals["eligible_cells"] if totals["eligible_cells"] else 0.0,
               "rate_denominator": "selected clustered tensors with at least two physical levels; one scalar index per cell",
               "layers": layers}
    if model is not None:
        summary["fault_model"] = model.name
    return summary


def apply_fault_pattern(encoding, pattern):
    """Return independent dense state from the baseline and saved static reads.

    No input is modified. A pattern cannot be applied to an already-corrupted
    encoding because the source fingerprint must match the original storage.
    """
    summarize_fault_pattern(encoding, pattern)
    state = decode_state(encoding)
    for name, entry in pattern["tensors"].items():
        record = encoding["clustered_tensors"][name]
        levels = physical_levels(record)
        levels.reshape(-1)[entry["positions"]] = entry["after_levels"]
        state[name] = decode_layer(record, levels=levels)
    return state
