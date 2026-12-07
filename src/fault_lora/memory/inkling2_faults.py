"""Static faults on the NVFP4 expert codes of Inkling 2 Mini (Step 15b; decisions D1-D4).

Scope (D1): the E2M1 codes of ``mlp.experts.w13_weight`` and ``w2_weight`` in layers 0-19; one
code = one 16-level cell. Everything else, including every scale and the MXFP8 experts of
layers 20-23, is reliable (D2). Level order (D3): codes sorted by value
(``nvfp4_codes.LEVEL_VALUES``), so -0 and +0 are adjacent levels 7 and 8.

Sampling reuses ``fault_lora.memory.faults`` unchanged. Each expert matrix of each fused
tensor is one *record*: its codes, mapped to D3 levels, wrapped as a clustered-tensor record
whose sorted codebook is the 16-value grid (``code_record``). Its transitions come from
``faults.generate_fault_pattern`` (mode ``adjacent``: Bernoulli p per cell, interior +/-1 with
50/50, boundaries inward) or ``faults.generate_device_fault_pattern`` (mode ``device``: a
``LevelFaultModel``, e.g. Akshath's CTT model) and are validated by
``faults.summarize_fault_pattern``. The seed of each record is derived from (pattern seed,
record name), so a record's faults do not depend on which other records are in scope.

Storage: at p = 0.2 the sparse lists of all 20.4 billion cells would take ~41 GB, so a pattern
is stored as its recipe (mode, probabilities, seed, scope) plus, per record, the derived seed,
the source fingerprint, counts, and a SHA-256 of the exact transitions. ``materialize``
regenerates the transitions and fails unless every checksum matches. Sparse lists can still
be written for small patterns (``save_sparse``).
"""

import hashlib
import math

import torch

from fault_lora.memory import faults
from fault_lora.memory import nvfp4_codes as nv
from fault_lora.memory.device_models import LevelFaultModel

KIND = "inkling2_nvfp4_code_faults_v1"
FAULT_LAYERS = tuple(range(20))
LOOP_START, LOOP_END = 6, 18
REGIONS = {"all": FAULT_LAYERS, "looped": tuple(range(LOOP_START, LOOP_END)),
           "nonlooped": tuple(i for i in FAULT_LAYERS if not LOOP_START <= i < LOOP_END)}
TENSORS = ("w13", "w2")
NUM_EXPERTS, HIDDEN, INTERMEDIATE = 128, 2304, 1152
CELLS_PER_EXPERT = {"w13": 2 * INTERMEDIATE * HIDDEN, "w2": HIDDEN * INTERMEDIATE}
CELLS_PER_LAYER = NUM_EXPERTS * sum(CELLS_PER_EXPERT.values())
SPARSE_BYTES_PER_FAULT = 8 + 1 + 1   # faults.py format: int64 position, uint8 before, uint8 after
SEED_RULE = "first 4 bytes (little-endian) of sha256('fault_lora.inkling2.v1|<seed>|<record name>')"


def region_cells(region):
    return len(REGIONS[region]) * CELLS_PER_LAYER


def checkpoint_name(layer, which, suffix=""):
    return f"model.llm.layers.{layer}.mlp.experts.{which}_weight{suffix}"


def record_name(layer, which, expert):
    return f"{checkpoint_name(layer, which)}/expert{expert:03d}"


def derived_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f"fault_lora.inkling2.v1|{seed}|{name}".encode()).digest()[:4], "little")


def code_record(codes):
    """A faults.py clustered record for one expert's codes [rows, cols]: indices are D3 levels."""
    levels = nv.codes_to_levels(codes)
    identity = torch.arange(nv.NUM_LEVELS, dtype=torch.int64)
    return {"codebook": torch.tensor(nv.LEVEL_VALUES, dtype=torch.float32), "indices": levels, "dtype": "torch.float32",
            "shape": list(levels.shape), "index_to_level": identity.clone(), "level_to_index": identity.clone()}


def single_record_encoding(name, record):
    return {"format_version": 1, "clustered_tensors": {name: record}, "untouched_state": {}}


def transitions_sha256(entry):
    digest = hashlib.sha256(b"fault_lora.inkling2.transitions.v1\n")
    for key in ("positions", "before_levels", "after_levels"):
        value = entry[key].contiguous()
        digest.update(str(value.dtype).encode() + b"\n")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def fault_spec(mode, *, probability=None, model=None):
    if mode == "adjacent":
        faults.validate_parameters(probability, 0)
        if model is not None:
            raise ValueError("adjacent mode takes a probability, not a fault model")
        return {"mode": mode, "fault_probability": float(probability)}
    if mode == "device":
        if not isinstance(model, LevelFaultModel) or probability is not None:
            raise ValueError("device mode takes a LevelFaultModel and no probability")
        if model.num_levels != nv.NUM_LEVELS:
            raise ValueError(f"The code cells have {nv.NUM_LEVELS} levels; the fault model has {model.num_levels}")
        model.validate()
        return {"mode": mode, "fault_model": model.to_dict()}
    raise ValueError("mode must be 'adjacent' or 'device'")


def requested_level_probabilities(spec):
    """(p_down, p_up) per level for either mode."""
    if spec["mode"] == "device":
        model = LevelFaultModel.from_dict(spec["fault_model"])
        return list(model.p_down), list(model.p_up)
    p, k = spec["fault_probability"], nv.NUM_LEVELS
    down = [0.0] + [p / 2] * (k - 2) + [p]
    up = [p] + [p / 2] * (k - 2) + [0.0]
    return down, up


def record_transitions(codes, name, spec, seed):
    """faults.py sparse pattern for one expert record, sampled with its derived seed."""
    encoding = single_record_encoding(name, code_record(codes))
    record_seed = derived_seed(seed, name)
    if spec["mode"] == "adjacent":
        pattern = faults.generate_fault_pattern(encoding, spec["fault_probability"], seed=record_seed)
    else:
        pattern = faults.generate_device_fault_pattern(encoding, LevelFaultModel.from_dict(spec["fault_model"]), seed=record_seed)
    return encoding, pattern, record_seed


def record_counts(encoding, pattern, name):
    """Counts from faults.summarize_fault_pattern (which validates the transitions) plus +/-0 sign flips."""
    summary = faults.summarize_fault_pattern(encoding, pattern)
    layer = summary["layers"][name]
    entry = pattern["tensors"][name]
    before, after = entry["before_levels"], entry["after_levels"]
    flips = int((((before == nv.NEG_ZERO_LEVEL) & (after == nv.POS_ZERO_LEVEL)) | ((before == nv.POS_ZERO_LEVEL) & (after == nv.NEG_ZERO_LEVEL))).sum())
    if flips != layer["actual_corrupted_cells"] - layer["decoded_weight_changes"]:
        raise AssertionError("Only -0 <-> +0 transitions may leave the decoded value unchanged")
    stored = torch.bincount(encoding["clustered_tensors"][name]["indices"].reshape(-1).long(), minlength=nv.NUM_LEVELS)
    return {"cells": layer["stored_cells"], "faults": layer["actual_corrupted_cells"], "value_changes": layer["decoded_weight_changes"],
            "zero_sign_flips": flips, "up": layer["upward_transitions"], "down": layer["downward_transitions"],
            "lower_boundary": layer["lower_boundary_transitions"], "upper_boundary": layer["upper_boundary_transitions"],
            "cells_per_level": stored.tolist(),
            "down_per_level": torch.bincount(before[after < before].long(), minlength=nv.NUM_LEVELS).tolist(),
            "up_per_level": torch.bincount(before[after > before].long(), minlength=nv.NUM_LEVELS).tolist()}


class CodeSource:
    """Checkpoint-named expert tensors from any object with get_tensor(name) and keys() (safetensors safe_open, or a dict)."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.available_layers = sorted({layer for layer in FAULT_LAYERS if checkpoint_name(layer, "w13") in set(tensors.keys())})
        self._cache = {}

    def get(self, name):
        return self.tensors[name] if isinstance(self.tensors, dict) else self.tensors.get_tensor(name)

    def packed(self, layer, which):
        key = (layer, which)
        if key not in self._cache:
            self._cache = {key: self.get(checkpoint_name(layer, which))}   # keep one fused tensor in memory
        return self._cache[key]

    def expert_codes(self, layer, which, expert):
        return nv.unpack(self.packed(layer, which)[expert])

    def scales(self, layer, which):
        return tuple(self.get(checkpoint_name(layer, which, s)) for s in ("_scale", "_amax", "_outer_scale_denominator"))


def scope_records(layers, num_experts=NUM_EXPERTS):
    return [(layer, which, expert) for layer in sorted(layers) for which in TENSORS for expert in range(num_experts)]


def generate_pattern(source, spec, *, seed, region="all", layers=None, num_experts=NUM_EXPERTS, keep_transitions=False):
    """Compact pattern: recipe + per-record seed, fingerprint, counts and transition checksum.

    ``layers`` restricts the region (it must be a subset of it), e.g. to the layers present in a slice file.
    With keep_transitions the faults.py sparse entries are also returned (second value), for tests and small patterns.
    """
    faults.validate_parameters(0.0, seed)
    region_layers = REGIONS[region]
    layers = tuple(region_layers if layers is None else sorted(layers))
    if not set(layers) <= set(region_layers) or not layers:
        raise ValueError(f"layers {layers} are not a nonempty subset of region {region!r}")
    missing = sorted(set(layers) - set(source.available_layers))
    if missing:
        raise ValueError(f"The code source lacks layers {missing}")
    records, transitions, seeds = {}, {}, {}
    for layer, which, expert in scope_records(layers, num_experts):
        name = record_name(layer, which, expert)
        encoding, pattern, record_seed = record_transitions(source.expert_codes(layer, which, expert), name, spec, seed)
        if record_seed in seeds:
            raise ValueError(f"Derived seed collision between {seeds[record_seed]} and {name}; choose another pattern seed")
        seeds[record_seed] = name
        entry = pattern["tensors"][name]
        records[name] = {"derived_seed": record_seed, "source_fingerprint": pattern["source_fingerprint"],
                         "transitions_sha256": transitions_sha256(entry), **record_counts(encoding, pattern, name)}
        if keep_transitions:
            transitions[name] = entry
    totals = aggregate(records)
    result = {"format_version": 1, "kind": KIND, **spec, "seed": seed, "region": region, "layers": list(layers),
              "tensors": [f"{w}_weight" for w in TENSORS], "num_experts": num_experts, "record_order": list(records),
              "records": records, "totals": totals, "seed_derivation": SEED_RULE, "storage": "regenerate",
              "torch_version": str(torch.__version__),
              "cell_representation": "one E2M1 code per 16-level cell; level = rank of the code's value (D3); -0/+0 adjacent",
              "reliable": "block scales, amax, outer scales, MXFP8 experts (layers 20-23) and every non-expert tensor"}
    return (result, transitions) if keep_transitions else result


def aggregate(records):
    keys = ("cells", "faults", "value_changes", "zero_sign_flips", "up", "down", "lower_boundary", "upper_boundary")
    totals = {key: sum(r[key] for r in records.values()) for key in keys}
    for key in ("cells_per_level", "down_per_level", "up_per_level"):
        totals[key] = [sum(r[key][lv] for r in records.values()) for lv in range(nv.NUM_LEVELS)]
    totals["realized_fault_rate"] = totals["faults"] / totals["cells"] if totals["cells"] else 0.0
    return totals


def materialize(source, pattern, name):
    """Regenerate one record's transitions and require them to match the stored checksum and fingerprint."""
    layer, which, expert = parse_record_name(name)
    spec = pattern_spec(pattern)
    _, regenerated, record_seed = record_transitions(source.expert_codes(layer, which, expert), name, spec, pattern["seed"])
    stored = pattern["records"][name]
    if record_seed != stored["derived_seed"] or regenerated["source_fingerprint"] != stored["source_fingerprint"]:
        raise ValueError(f"{name}: pattern belongs to different source codes or seed")
    entry = regenerated["tensors"][name]
    if transitions_sha256(entry) != stored["transitions_sha256"]:
        raise ValueError(f"{name}: regenerated transitions differ from the stored checksum")
    return entry


def pattern_spec(pattern):
    if pattern.get("format_version") != 1 or pattern.get("kind") != KIND:
        raise ValueError("Not an Inkling 2 code fault pattern")
    if pattern["mode"] == "adjacent":
        return fault_spec("adjacent", probability=pattern["fault_probability"])
    return fault_spec("device", model=LevelFaultModel.from_dict(pattern["fault_model"]))


def parse_record_name(name):
    tensor, expert = name.rsplit("/expert", 1)
    layer = int(tensor.split(".layers.")[1].split(".")[0])
    which = tensor.rsplit(".", 1)[1].removesuffix("_weight")
    return layer, which, int(expert)


def faulty_packed(source, pattern, layer, which, on_entry=None):
    """The fused packed uint8 tensor with this pattern's transitions applied (a new tensor; the source is unchanged).

    ``on_entry(layer, which, expert, entry)`` sees every regenerated, checksum-verified record (e.g. for statistics).
    """
    packed = source.packed(layer, which)
    out = packed.clone()
    level_to_code = torch.tensor(nv.LEVEL_TO_CODE, dtype=torch.uint8)
    for expert in range(pattern["num_experts"]):
        name = record_name(layer, which, expert)
        if name not in pattern["records"]:
            continue
        entry = materialize(source, pattern, name)
        if on_entry is not None:
            on_entry(layer, which, expert, entry)
        if entry["positions"].numel():
            codes = nv.unpack(packed[expert]).reshape(-1)
            codes[entry["positions"]] = level_to_code[entry["after_levels"].long()]
            out[expert] = nv.pack(codes.reshape(packed.shape[1], -1))
    return out


def faulty_decoded(source, pattern, layer, which, dtype=torch.bfloat16, on_entry=None, *, decode=None):
    """Decoded weight in transformers' layout (gate_up_proj de-interleaved), faults applied; all scales reliable.

    Faults are applied to the 4-bit codes first (``faulty_packed``); ``decode`` (nvfp4_codes variant, default
    bit-identical to from_pretrained) only sets how the faulty codes become weights.
    """
    scale, amax, denominator = source.scales(layer, which)
    weight = nv.decode_packed(faulty_packed(source, pattern, layer, which, on_entry), scale, amax, denominator, dtype, decode=decode)
    return nv.deinterleave_gate_up(weight) if which == "w13" else weight


def expert_parameters(model, layer):
    """{'w13': gate_up_proj, 'w2': down_proj} of one layer, also when peft has wrapped the experts module."""
    import re

    found = {}
    for name, param in model.named_parameters():
        match = re.search(rf"\.layers\.{layer}\.mlp\.experts\.(?:base_layer\.)*(gate_up_proj|down_proj)$", name)
        if match:
            found["w13" if match.group(1) == "gate_up_proj" else "w2"] = param
    if set(found) != set(TENSORS):
        raise KeyError(f"Layer {layer} experts not found")
    return found


@torch.no_grad()
def write_expert_weights(model, source, layers, pattern=None, on_entry=None, *, decode=None):
    """Decode (clean, or with ``pattern`` applied) and copy into the model's expert parameters, layer by layer.

    ``decode``: nvfp4_codes decode variant; None = DEFAULT_DECODE (bit-identical to transformers' from_pretrained).

    Only the packed codes of one fused tensor and its decoded copy are held at a time; the source is not modified.
    """
    for layer in layers:
        params = expert_parameters(model, layer)
        for which in TENSORS:
            if pattern is None:
                scale, amax, denominator = source.scales(layer, which)
                value = nv.decode_packed(source.packed(layer, which), scale, amax, denominator, params[which].dtype, decode=decode)
                value = nv.deinterleave_gate_up(value) if which == "w13" else value
            else:
                value = faulty_decoded(source, pattern, layer, which, params[which].dtype, on_entry, decode=decode)
            if value.shape != params[which].shape:
                raise ValueError(f"Layer {layer} {which}: decoded {tuple(value.shape)} vs parameter {tuple(params[which].shape)}")
            params[which].copy_(value.to(params[which].device))


def save_sparse(source, pattern, path):
    """Write the exact sparse transitions (faults.py format) of every record; only sensible for small patterns."""
    torch.save({"pattern_kind": KIND, "records": {name: materialize(source, pattern, name) for name in pattern["record_order"]}}, path)


def storage_estimate(cells, probabilities):
    """Expected sparse-list size per probability, in faults.py's format (8 + 1 + 1 bytes per fault)."""
    return [{"fault_probability": p, "expected_faults": cells * p, "sparse_bytes": cells * p * SPARSE_BYTES_PER_FAULT,
             "sparse_gb": cells * p * SPARSE_BYTES_PER_FAULT / 1e9} for p in probabilities]


def expected_rate(spec, cells_per_level):
    down, up = requested_level_probabilities(spec)
    total = sum(cells_per_level)
    return sum(c * (d + u) for c, d, u in zip(cells_per_level, down, up)) / total


def level_rows(pattern):
    """Per-level realized vs requested transitions, for level_faults.per_level_z_scores."""
    down, up = requested_level_probabilities(pattern)
    t = pattern["totals"]
    return {"cells": t["cells_per_level"], "requested_down": down, "requested_up": up,
            "down_transitions": t["down_per_level"], "up_transitions": t["up_per_level"]}


def expected_faults(pattern):
    down, up = requested_level_probabilities(pattern)
    t = pattern["totals"]
    mean = sum(c * (d + u) for c, d, u in zip(t["cells_per_level"], down, up))
    variance = sum(c * (d + u) * (1 - d - u) for c, d, u in zip(t["cells_per_level"], down, up))
    return mean, math.sqrt(variance)
