"""Step 15c-fix: diagnose the 01 load-check failure (our NVFP4 decode vs the tensors from_pretrained produces).

Device-agnostic pieces used by scripts/diag_inkling2_decode.py; the tiny-model tests run them on CPU.

- ``MATH_VARIANTS``: ways to turn (packed codes, block scales, amax, outer-scale denominator) into weights, in the
  checkpoint's row order. Each one is a hypothesis about transformers' arithmetic; none is assumed correct.
- ``LAYOUTS``: row orders / transposes applied after decoding (w13 interleaved vs concatenated gate/up, transposed).
- ``compare``: bit identity, fraction of differing elements, max |diff|, max distance in ULPs of the runtime dtype,
  and up to 5 sample elements with their provenance (code, block scale, amax, denominator, ours, theirs).
- ``LoaderTrace``: read-only wrappers around transformers' loader functions that record what ``from_pretrained``
  actually ran for the expert tensors (cast dtypes, op inputs and outputs, the tensor handed to the model).
"""

from contextlib import ExitStack
import hashlib
import inspect
import re

import torch

from fault_lora.memory import nvfp4_codes as nv

CHUNK = 8                       # experts per chunk, as in transformers' op and decode_codes
SAMPLES = 5
CURRENT_LAYOUT = {"w13": "concat_gate_up", "w2": "as_stored"}
CURRENT_MATH = "ours_current"
EXPERT_KEY = re.compile(r"layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight(_scale|_amax|_outer_scale_denominator)?$")
TARGET_KEY = re.compile(r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
TARGET_TO_WHICH = {"gate_up_proj": "w13", "down_proj": "w2"}


# ----------------------------------------------------------------------------------------------- math variants

def _byte_to_values(device):
    """transformers' lookup: byte -> (E2M1[low nibble], E2M1[high nibble]), float32."""
    table = torch.tensor(nv.E2M1_VALUES, dtype=torch.float32, device=device)
    byte = torch.arange(256, device=device)
    return torch.stack((table[byte & 0xF], table[byte >> 4]), dim=-1)


def _decode(packed, scale, amax, denominator, dtype, *, order="hf", compute=torch.float32):
    """Chunked decode with a chosen order of operations.

    order: 'hf'                ((E2M1 * block_scale) * (amax / den)), transformers' order
           'scale_factor_first' E2M1 * (block_scale * (amax / den))
           'amax_then_divide'   ((E2M1 * block_scale) * amax) / den
           'no_outer_scale'     E2M1 * block_scale (no amax / den factor)
    compute: dtype of every intermediate (float32, or bfloat16 for 'every step in bf16').
    """
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed codes must be uint8, got {packed.dtype}")
    num_experts, rows, half = packed.shape
    columns = 2 * half
    lookup = _byte_to_values(packed.device).to(compute)
    amax_c, den_c = amax.to(compute), denominator.reshape(-1)[0].to(compute)
    factor = amax_c / den_c
    out = torch.empty(num_experts, rows, columns, dtype=dtype, device=packed.device)
    for start in range(0, num_experts, CHUNK):
        ex = slice(start, start + CHUNK)
        block = scale[ex].to(compute)
        values = lookup[packed[ex].long()].view(*block.shape, nv.BLOCK)
        if order == "hf":
            values = values * block[..., None]
            values = values * factor[ex, None, None, None]
        elif order == "scale_factor_first":
            values = values * (block * factor[ex, None, None])[..., None]
        elif order == "amax_then_divide":
            values = (values * block[..., None]) * amax_c[ex, None, None, None]
            values = values / den_c
        elif order == "no_outer_scale":
            values = values * block[..., None]
        else:
            raise ValueError(f"unknown order {order!r}")
        out[ex] = values.reshape(-1, rows, columns).to(dtype)
    return out


def _cast_through(tensor, dtype):
    """What the loader's ``tensor.to(dtype)`` leaves, brought back to float32 for the math."""
    return tensor.to(dtype).float()


def _transformers_op(packed, scale, amax, denominator, dtype):
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    if dtype != torch.bfloat16:
        raise ValueError("Inkling2LoopDequantizeExperts without a model casts to bfloat16")
    names = ["w", "s", "a", "d"]
    return Inkling2LoopDequantizeExperts().convert(dict(zip(names, (packed, scale, amax, denominator))), names, ["out"])["out"]


def _ours_cpu(packed, scale, amax, denominator, dtype):
    out = nv.decode_packed(packed.cpu(), scale.cpu(), amax.cpu(), denominator.cpu(), dtype)
    return out.to(packed.device)


MATH_VARIANTS = {
    "ours_current": ("fault_lora.memory.nvfp4_codes.decode_packed with its default decode, on the job's device "
                     "(the decode 01 checks)", lambda p, s, a, d, t: nv.decode_packed(p, s, a, d, t)),
    "ours_current_cpu": ("the same decode_packed on CPU, as 01_load_check runs it",
                         _ours_cpu),
    "ours_fp32_scales": ("decode_packed(decode='fp32_scales'): the decode used before Step 15c-fix",
                         lambda p, s, a, d, t: nv.decode_packed(p, s, a, d, t, decode=nv.DECODE_FP32_SCALES)),
    "fp32_hf_order": ("float32, transformers' byte table and order: (E2M1*block_scale)*(amax/den), one final cast",
                      lambda p, s, a, d, t: _decode(p, s, a, d, t)),
    "bf16_every_step": ("the same order with every operand and product in bfloat16",
                        lambda p, s, a, d, t: _decode(p, s, a, d, t, compute=torch.bfloat16)),
    "fp32_scale_times_factor_first": ("float32 E2M1*(block_scale*(amax/den)), one final cast",
                                      lambda p, s, a, d, t: _decode(p, s, a, d, t, order="scale_factor_first")),
    "fp32_amax_then_divide": ("float32 ((E2M1*block_scale)*amax)/den, one final cast",
                              lambda p, s, a, d, t: _decode(p, s, a, d, t, order="amax_then_divide")),
    "no_outer_scale": ("float32 E2M1*block_scale only (amax/den factor left out)",
                       lambda p, s, a, d, t: _decode(p, s, a, d, t, order="no_outer_scale")),
    "sources_cast_to_param_dtype": ("all four sources first cast to the param dtype (packed via param dtype back to uint8), "
                                    "then fp32_hf_order",
                                    lambda p, s, a, d, t: _decode(p.to(t).to(torch.uint8), _cast_through(s, t),
                                                                  _cast_through(a, t), _cast_through(d, t), t)),
    "amax_cast_to_param_dtype_only": ("amax first cast to the param dtype, everything else as fp32_hf_order",
                                      lambda p, s, a, d, t: _decode(p, s, _cast_through(a, t), d, t)),
    "denominator_cast_to_param_dtype_only": ("outer-scale denominator first cast to the param dtype, else fp32_hf_order",
                                             lambda p, s, a, d, t: _decode(p, s, a, _cast_through(d, t), t)),
    "transformers_op_on_checkpoint": ("transformers' Inkling2LoopDequantizeExperts.convert called directly on the "
                                      "checkpoint tensors (Part 2 check)", _transformers_op),
}
RECEIVED_VARIANT = "transformers_op_on_received_inputs"
RECEIVED_DESCRIPTION = ("transformers' Inkling2LoopDequantizeExperts.convert on the inputs it received during "
                        "from_pretrained (captured by LoaderTrace; only for the traced layers)")


def decode_variant(name, packed, scale, amax, denominator, dtype):
    return MATH_VARIANTS[name][1](packed, scale, amax, denominator, dtype)


# ----------------------------------------------------------------------------------------------------- layouts

def _deinterleave_rows(t):
    return nv.deinterleave_gate_up(t)


def _interleave_rows(t):
    return nv.interleave_gate_up(t)


def _src_identity(r, rows):
    return r


def _src_concat(r, rows):
    """Output row r of deinterleave (gates, then ups) comes from checkpoint row 2*(r % half) + r // half."""
    half = rows // 2
    return 2 * (r % half) + r // half


def _src_interleave(r, rows):
    """Output row r of interleave_gate_up comes from checkpoint row (r % 2) * half + r // 2."""
    return (r % 2) * (rows // 2) + r // 2


def _transposed(fn):
    return lambda t: fn(t).transpose(1, 2).contiguous()


# name -> (tensors it applies to, description, forward, checkpoint-row map, transposed)
LAYOUTS = {
    "concat_gate_up": (("w13",), "rows de-interleaved to all gate rows then all up rows (transformers' Interleave(dim=1); "
                       "current)", _deinterleave_rows, _src_concat, False),
    "interleaved_as_stored": (("w13",), "checkpoint row order kept (gate/up alternating)", lambda t: t.contiguous(),
                              _src_identity, False),
    "interleave_inverse": (("w13",), "the inverse reorder (interleave_gate_up)", _interleave_rows, _src_interleave, False),
    "concat_gate_up_transposed": (("w13",), "concat_gate_up, then last two axes swapped", _transposed(_deinterleave_rows),
                                  _src_concat, True),
    "interleaved_as_stored_transposed": (("w13",), "checkpoint order, last two axes swapped", _transposed(lambda t: t),
                                         _src_identity, True),
    "as_stored": (("w2",), "checkpoint layout (current)", lambda t: t.contiguous(), _src_identity, False),
    "as_stored_transposed": (("w2",), "checkpoint layout, last two axes swapped", _transposed(lambda t: t), _src_identity, True),
}


def layouts_for(which):
    return [name for name, spec in LAYOUTS.items() if which in spec[0]]


def apply_layout(name, decoded):
    return LAYOUTS[name][2](decoded)


def checkpoint_index(layout, index, decoded_shape):
    """(expert, row, column) of the checkpoint-layout element that ``layout`` puts at runtime ``index``."""
    _, rows, _ = decoded_shape
    e, i, j = index
    _, _, _, row_map, transposed = LAYOUTS[layout]
    if transposed:
        i, j = j, i
    return e, row_map(i, rows), j


# -------------------------------------------------------------------------------------------------- comparison

def ordered_bits(tensor):
    """Integers whose differences count representable steps (ULPs) of the tensor's float dtype; -0 and +0 map to 0."""
    size = tensor.element_size()
    if size == 2:
        bits, mask = tensor.contiguous().view(torch.int16).to(torch.int32), 0x7FFF
    elif size == 4:
        bits, mask = tensor.contiguous().view(torch.int32).to(torch.int64), 0x7FFFFFFF
    else:
        raise TypeError(f"ULP distance needs a 2- or 4-byte float dtype, got {tensor.dtype}")
    magnitude = bits & mask
    return torch.where(bits < 0, -magnitude, magnitude)


def ulp_distance(a, b):
    if a.dtype != b.dtype:
        raise TypeError(f"ULP distance needs equal dtypes, got {a.dtype} and {b.dtype}")
    return (ordered_bits(a).to(torch.int64) - ordered_bits(b).to(torch.int64)).abs()


def _bit_view(tensor):
    return tensor.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()])


def compare(candidate, runtime, *, samples=SAMPLES):
    """Elementwise comparison of two tensors of the same shape and dtype, in expert chunks.

    Returns the metrics and the flat indices of up to ``samples`` elements: the differing elements with the largest
    ULP distance (ties: lowest index), or evenly spaced elements when nothing differs.
    """
    if tuple(candidate.shape) != tuple(runtime.shape) or candidate.dtype != runtime.dtype:
        return {"comparable": False, "candidate_shape": list(candidate.shape), "runtime_shape": list(runtime.shape),
                "candidate_dtype": str(candidate.dtype), "runtime_dtype": str(runtime.dtype), "bit_identical": False}
    total = runtime.numel()
    per_expert = total // runtime.shape[0] if runtime.dim() and runtime.shape[0] else total
    differing, max_abs, max_ulp, nan_c, nan_r = 0, 0.0, 0, 0, 0
    best_keys = torch.empty(0, dtype=torch.int64)
    best_index = torch.empty(0, dtype=torch.int64)
    for start in range(0, runtime.shape[0], CHUNK):
        a, b = candidate[start:start + CHUNK], runtime[start:start + CHUNK]
        neq = (_bit_view(a) != _bit_view(b)).reshape(-1)
        count = int(neq.sum())
        nan_c += int(torch.isnan(a).sum())
        nan_r += int(torch.isnan(b).sum())
        if not count:
            continue
        differing += count
        diff = (a.float() - b.float()).abs().reshape(-1)
        finite = diff[~torch.isnan(diff)]
        if finite.numel():
            max_abs = max(max_abs, float(finite.max()))
        ulp = ulp_distance(a, b).reshape(-1)
        max_ulp = max(max_ulp, int(ulp.max()))
        key = torch.where(neq, ulp + 1, torch.zeros_like(ulp))
        k = min(samples, count)
        top = torch.topk(key, k, sorted=True)
        keys = torch.cat((best_keys, top.values.cpu()))
        index = torch.cat((best_index, top.indices.cpu() + start * per_expert))
        order = sorted(range(len(keys)), key=lambda n: (-int(keys[n]), int(index[n])))[:samples]
        best_keys, best_index = keys[order], index[order]
    if differing:
        picks = [int(i) for i in best_index]
        sample_rule = f"the {len(picks)} differing elements with the largest ULP distance (ties: lowest flat index)"
    else:
        picks = sorted({(total - 1) * n // max(1, samples - 1) for n in range(samples)}) if total else []
        sample_rule = f"{len(picks)} evenly spaced elements (no element differs)"
    return {"comparable": True, "bit_identical": differing == 0, "elements": total, "differing_elements": differing,
            "fraction_differing": differing / total if total else 0.0, "max_abs_diff": max_abs,
            "max_ulp_diff": max_ulp, "ulp_dtype": str(runtime.dtype), "nan_candidate": nan_c, "nan_runtime": nan_r,
            "sample_rule": sample_rule, "_sample_flat_indices": picks}


def unravel(flat, shape):
    out = []
    for size in reversed(shape):
        out.append(flat % size)
        flat //= size
    return tuple(reversed(out))


def describe_samples(flat_indices, layout, packed, scale, amax, denominator, candidate, runtime):
    """Provenance of sampled runtime elements: the checkpoint code, scales and both values."""
    decoded_shape = (packed.shape[0], packed.shape[1], 2 * packed.shape[2])
    den = float(denominator.reshape(-1)[0].float())
    rows = []
    for flat in flat_indices:
        index = unravel(flat, tuple(runtime.shape))
        e, r, c = checkpoint_index(layout, index, decoded_shape)
        byte = int(packed[e, r, c // 2])
        code = byte & 0xF if c % 2 == 0 else byte >> 4
        block = float(scale[e, r, c // nv.BLOCK].float())
        a = float(amax[e].float())
        factor = float(amax[e].float() / denominator.reshape(-1)[0].float())     # float32, as transformers computes it
        ours, theirs = candidate[index], runtime[index]
        rows.append({"runtime_index": list(index), "checkpoint_index": [e, r, c], "code": code, "e2m1": nv.E2M1_VALUES[code],
                     "block_scale": block, "amax": a, "outer_scale_denominator": den, "outer_scale_factor_fp32": factor,
                     "exact_value_float64": nv.E2M1_VALUES[code] * block * a / den,
                     "ours": float(ours.float()), "theirs": float(theirs.float()),
                     "abs_diff": abs(float(ours.float()) - float(theirs.float())),
                     "ulp_diff": int(ulp_distance(ours.reshape(1), theirs.reshape(1))[0]),
                     "ours_bits": f"0x{int(_bit_view(ours.reshape(1))[0]) & 0xFFFF:04x}" if ours.element_size() == 2 else None,
                     "theirs_bits": f"0x{int(_bit_view(theirs.reshape(1))[0]) & 0xFFFF:04x}" if theirs.element_size() == 2 else None})
    return rows


def compare_all(inputs, runtime, which, *, extra=None, math_names=None):
    """Every math variant x every layout of ``which`` against the runtime tensor.

    ``inputs`` = (packed, scale, amax, denominator) on the device to compute on; ``extra`` maps further variant names
    to (description, decoded checkpoint-layout tensor). Returns {"<math>|<layout>": result}.
    """
    packed, scale, amax, denominator = inputs
    results = {}
    names = list(MATH_VARIANTS) if math_names is None else list(math_names)
    decoded_by_name = {name: None for name in names}
    decoded_by_name.update({name: value for name, (_, value) in (extra or {}).items()})
    descriptions = {name: MATH_VARIANTS[name][0] for name in names}
    descriptions.update({name: description for name, (description, _) in (extra or {}).items()})
    for name, decoded in decoded_by_name.items():
        if decoded is None:
            try:
                decoded = decode_variant(name, packed, scale, amax, denominator, runtime.dtype)
            except Exception as error:      # noqa: BLE001 - one failing variant must not stop the diagnosis
                for layout in layouts_for(which):
                    results[f"{name}|{layout}"] = {"math": name, "layout": layout, "math_description": descriptions[name],
                                                   "layout_description": LAYOUTS[layout][1], "comparable": False,
                                                   "bit_identical": False, "error": f"{type(error).__name__}: {error}"}
                continue
        for layout in layouts_for(which):
            candidate = apply_layout(layout, decoded)
            result = compare(candidate, runtime)
            picks = result.pop("_sample_flat_indices", [])
            if result["comparable"]:
                result["samples"] = describe_samples(picks, layout, packed, scale, amax, denominator, candidate, runtime)
            results[f"{name}|{layout}"] = {"math": name, "layout": layout, "math_description": descriptions[name],
                                           "layout_description": LAYOUTS[layout][1], **result}
            del candidate
        del decoded
    return results


def rank_key(result):
    return (not result["comparable"], not result["bit_identical"], result.get("fraction_differing", 1.0),
            result.get("max_ulp_diff", float("inf")), result.get("max_abs_diff", float("inf")))


def closest(results):
    """The variant key with the best rank (bit-identical first, then fewest differing elements, then ULPs, then |diff|);
    ties go to the earlier key in ``results``."""
    keys = list(results)
    return min(keys, key=lambda k: (rank_key(results[k]), keys.index(k)))


def choose_global(per_tensor, eligible_math):
    """One math variant for all tensors, with each tensor kind's best layout under it.

    ``per_tensor``: {"layer00.w13": {"<math>|<layout>": result}}. Score per math: tensors bit-identical (more is better),
    then total differing elements, then max ULP. Returns (math, {which: layout}, score table).
    """
    table = {}
    for math in eligible_math:
        layouts, identical, differing, worst_ulp = {}, 0, 0, 0
        for which in ("w13", "w2"):
            keys = [k for k in per_tensor if k.endswith(f".{which}")]
            if not keys:
                continue
            best = None
            for layout in layouts_for(which):
                rows = [per_tensor[k].get(f"{math}|{layout}") for k in keys]
                if any(r is None or not r["comparable"] for r in rows):
                    continue
                score = (-sum(r["bit_identical"] for r in rows), sum(r["differing_elements"] for r in rows),
                         max(r["max_ulp_diff"] for r in rows))
                if best is None or score < best[0]:
                    best = (score, layout)
            if best is None:
                break
            layouts[which] = best[1]
            identical += -best[0][0]
            differing += best[0][1]
            worst_ulp = max(worst_ulp, best[0][2])
        else:
            table[math] = {"layouts": layouts, "tensors_bit_identical": identical, "differing_elements": differing,
                           "max_ulp_diff": worst_ulp}
    if not table:
        raise ValueError("No eligible variant is comparable with every runtime tensor")
    order = list(table)
    math = min(order, key=lambda m: (-table[m]["tensors_bit_identical"], table[m]["differing_elements"],
                                     table[m]["max_ulp_diff"], order.index(m)))
    return math, table[math]["layouts"], table


# ------------------------------------------------------------------------------------------------ runtime tensors

def runtime_tensor_info(model, layer):
    """Every parameter and buffer of one layer's experts module as the model holds it."""
    pattern = re.compile(rf"(^|\.)layers\.{layer}\.mlp\.experts\.")
    info = {}
    for kind, items in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in items:
            if pattern.search(name):
                info[name] = {"kind": kind, "shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device),
                              "class": type(tensor).__name__, "data_class": type(tensor.data).__name__,
                              "state": storage_state(tensor)}
    return info


def storage_state(tensor):
    if tensor.dtype == torch.bfloat16:
        return "bf16"
    if tensor.dtype == torch.float32:
        return "fp32"
    if tensor.dtype in (torch.uint8, torch.int8) or "float8" in str(tensor.dtype) or "float4" in str(tensor.dtype):
        return f"still quantized ({tensor.dtype})"
    return str(tensor.dtype)


def tensor_sha256(tensor):
    return hashlib.sha256(_bit_view(tensor.detach()).cpu().numpy().tobytes()).hexdigest()


# --------------------------------------------------------------------------------------------- source locations

def _line_of(obj, needle):
    lines, start = inspect.getsourcelines(obj)
    for offset, line in enumerate(lines):
        if needle in line:
            return start + offset, line.strip()
    return None, None


SOURCE_NEEDLES = (
    ("core_model_loading", "convert_and_load_state_dict_in_model", "_dtype = dtype",
     "loader: the cast dtype of every checkpoint tensor starts as from_pretrained's dtype"),
    ("core_model_loading", "convert_and_load_state_dict_in_model",
     "elif empty_param is not None and empty_param.dtype != _dtype and not needs_quantization",
     "loader: ... or the target param's dtype when it differs"),
    ("core_model_loading", "convert_and_load_state_dict_in_model", "future_or_tensor = spawn_materialize(",
     "loader: each source tensor is materialized with that dtype"),
    ("core_model_loading", "_materialize_copy", "tensor = tensor.to(device=device, dtype=dtype)",
     "loader: the cast itself"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "dtype = model.get_parameter(full_layer_name).dtype",
     "op: output dtype = target param dtype"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "e2m1_values = torch.tensor(self.E2M1_VALUES",
     "op: E2M1 table (torch default dtype)"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "expert_factor = amax.float() / denominator.float()",
     "op: outer factor = amax.float() / denominator.float()"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "block_scale = scale[experts].float()",
     "op: block scale to float32"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "codes = weight[experts].to(torch.uint8).long()",
     "op: packed bytes to uint8 (whatever dtype they arrived in)"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert",
     "values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]",
     "op: multiplication 1, E2M1 value * block scale"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "values = values * expert_factor[experts, None, None, None]",
     "op: multiplication 2, * outer factor"),
    ("core_model_loading", "Inkling2LoopDequantizeExperts.convert", "output[experts] = values.reshape(-1, rows, columns).to(dtype)",
     "op: final cast"),
    ("core_model_loading", "Interleave.convert", "tensor = tensor.reshape(shape).transpose(self.dim, self.dim + 1)",
     "w13 row reorder"),
    ("conversion_mapping", None, "operations=[Inkling2LoopDequantizeExperts(), Interleave(dim=1)],",
     "mapping: w13_* -> gate_up_proj"),
    ("conversion_mapping", None, "operations=[Inkling2LoopDequantizeExperts()],", "mapping: w2_* -> down_proj"),
)


def source_locations():
    """File and line of every statement on the expert loading path in the installed transformers."""
    import importlib

    out = []
    for module_name, qualname, needle, label in SOURCE_NEEDLES:
        module = importlib.import_module(f"transformers.{module_name}")
        obj = module
        for part in (qualname or "").split("."):
            obj = getattr(obj, part) if part else obj
        obj = inspect.unwrap(obj)             # @torch.no_grad() wraps the op's convert; report the real file
        line, code = _line_of(obj, needle)
        out.append({"label": label, "file": inspect.getsourcefile(obj), "function": qualname or "(module)",
                    "line": line, "code": code, "found": line is not None})
    return out


def source_file_hashes():
    import importlib

    out = {}
    for name in ("core_model_loading", "conversion_mapping", "modeling_utils"):
        path = inspect.getsourcefile(importlib.import_module(f"transformers.{name}"))
        with open(path, "rb") as handle:
            out[path] = hashlib.sha256(handle.read()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------- loader trace

def _src_dtype(tensor):
    getter = getattr(tensor, "get_dtype", None)
    return str(getter()) if callable(getter) else str(getattr(tensor, "dtype", type(tensor).__name__))


def _layer_of(name):
    match = re.search(r"layers\.(\d+)\.", name or "")
    return int(match.group(1)) if match else None


def shadow_first_chunk(weight, scale, amax, denominator, dtype):
    """Re-run the op's statements on the first chunk of the received inputs and record each intermediate's dtype."""
    steps = []
    e2m1_values = torch.tensor(nv.E2M1_VALUES, device=weight.device)
    steps.append(("e2m1_values = torch.tensor(E2M1_VALUES)", str(e2m1_values.dtype)))
    byte = torch.arange(256, device=weight.device)
    byte_to_values = torch.stack((e2m1_values[byte & 0xF], e2m1_values[byte >> 4]), dim=-1)
    steps.append(("byte_to_values", str(byte_to_values.dtype)))
    amax_f, den_f = amax.float(), denominator.float()
    steps.append((f"amax.float() [received {amax.dtype}]", str(amax_f.dtype)))
    steps.append((f"denominator.float() [received {denominator.dtype}]", str(den_f.dtype)))
    expert_factor = amax_f / den_f
    steps.append(("expert_factor = amax.float() / denominator.float()", str(expert_factor.dtype)))
    ex = slice(0, CHUNK)
    block_scale = scale[ex].float()
    steps.append((f"block_scale = scale[experts].float() [received {scale.dtype}]", str(block_scale.dtype)))
    codes = weight[ex].to(torch.uint8).long()
    steps.append((f"codes = weight[experts].to(torch.uint8).long() [received {weight.dtype}]", str(codes.dtype)))
    looked_up = byte_to_values[codes].view(*block_scale.shape, 16)
    values = looked_up * block_scale[..., None]
    steps.append((f"values = byte_to_values[codes] ({looked_up.dtype}) * block_scale ({block_scale.dtype})", str(values.dtype)))
    values = values * expert_factor[ex, None, None, None]
    steps.append((f"values = values * expert_factor ({expert_factor.dtype})", str(values.dtype)))
    rows, columns = weight.shape[1], weight.shape[2] * 2
    out = values.reshape(-1, rows, columns).to(dtype)
    steps.append((f"output = values.to({dtype})", str(out.dtype)))
    return [{"statement": s, "result_dtype": d} for s, d in steps], out


class LoaderTrace:
    """Context manager: wraps transformers' loader functions (calls pass straight through) and records the expert path.

    - every expert checkpoint key: the dtype it was stored in and the dtype/device the loader materialized it with;
    - every Inkling2LoopDequantizeExperts / Interleave call on experts: input and output dtypes, shapes, devices,
      the torch default dtype; for ``capture_layers`` also CPU copies of the received inputs and a dtype-annotated
      re-run of the op's statements on the first chunk (checked bit-identical against the op's own output);
    - every expert tensor handed to set_param_for_module: dtype, shape, device, and (for ``capture_layers``) SHA-256;
    - expert-related missing / unexpected / mismatched keys and conversion errors of the loading report.
    """

    def __init__(self, capture_layers=()):
        self.capture_layers = set(capture_layers)
        self.casts, self.ops, self.set_params, self.received, self.loading = [], [], [], {}, {}
        self._last_materialize = None
        self.originals = {}

    def __enter__(self):
        from transformers import core_model_loading as cml
        from transformers import modeling_utils as mu

        self._stack = ExitStack()
        trace = self

        def patch(owner, name, wrapper):
            original = getattr(owner, name)
            self.originals[f"{owner.__name__}.{name}"] = original
            setattr(owner, name, wrapper(original))
            self._stack.callback(setattr, owner, name, original)

        def spawn_wrapper(original):
            def spawn_materialize(thread_pool, tensor, device=None, dtype=None, *args, **kwargs):
                trace._last_materialize = {"checkpoint_dtype": _src_dtype(tensor), "materialize_dtype": str(dtype),
                                           "materialize_device": str(device)}
                return original(thread_pool, tensor, device, dtype, *args, **kwargs)
            return spawn_materialize

        def add_tensor_wrapper(original):
            def add_tensor(self_, target_key, source_key, source_pattern, future):
                if EXPERT_KEY.search(source_key or ""):
                    trace.casts.append({"checkpoint_key": source_key, "target_key": target_key, "source_pattern": source_pattern,
                                        **(trace._last_materialize or {})})
                return original(self_, target_key, source_key, source_pattern, future)
            return add_tensor

        def dequant_wrapper(original):
            def convert(self_, input_dict, source_patterns, target_patterns, model=None, full_layer_name=None, **kwargs):
                tensors = {k: (v[0] if isinstance(v, list) else v) for k, v in input_dict.items()}
                try:
                    param_dtype = model.get_parameter(full_layer_name).dtype
                except (AttributeError, TypeError):
                    param_dtype = None
                out = original(self_, input_dict, source_patterns, target_patterns, model=model, full_layer_name=full_layer_name, **kwargs)
                result = next(iter(out.values()))
                result = result[0] if isinstance(result, list) else result
                layer = _layer_of(full_layer_name)
                call = {"op": type(self_).__name__, "full_layer_name": full_layer_name, "layer": layer,
                        "source_patterns": list(source_patterns), "target_patterns": list(target_patterns),
                        "inputs": {k: {"dtype": str(v.dtype), "shape": list(v.shape), "device": str(v.device)} for k, v in tensors.items()},
                        "param_dtype_seen_by_op": str(param_dtype), "torch_default_dtype": str(torch.get_default_dtype()),
                        "output": {"dtype": str(result.dtype), "shape": list(result.shape), "device": str(result.device)}}
                if layer in trace.capture_layers and len(tensors) == 4:
                    weight, scale, amax, den = (tensors[p] for p in source_patterns)
                    which = "w13" if "w13" in source_patterns[0] else "w2"
                    as_uint8 = weight.to(torch.uint8)
                    exact = bool(torch.equal(as_uint8.to(weight.dtype), weight))
                    steps, shadow = shadow_first_chunk(weight, scale, amax, den, result.dtype)
                    call["packed_values_exact_in_received_dtype"] = exact
                    call["shadow_steps"] = steps
                    call["shadow_first_chunk_bit_identical_to_op"] = bool(torch.equal(_bit_view(shadow), _bit_view(result[:CHUNK])))
                    trace.received[(layer, which)] = {"packed": as_uint8.cpu(), "scale": scale.detach().cpu(),
                                                      "amax": amax.detach().cpu(), "denominator": den.detach().cpu(),
                                                      "dtypes": {k: str(v.dtype) for k, v in zip(("packed", "scale", "amax", "denominator"),
                                                                                                  (weight, scale, amax, den))}}
                trace.ops.append(call)
                return out
            return convert

        def interleave_wrapper(original):
            def convert(self_, input_dict, source_patterns, target_patterns, **kwargs):
                tensor = next(iter(input_dict.values()))
                tensor = tensor[0] if isinstance(tensor, list) else tensor
                out = original(self_, input_dict, source_patterns, target_patterns, **kwargs)
                name = kwargs.get("full_layer_name")
                if name and TARGET_KEY.search(name):
                    result = next(iter(out.values()))
                    trace.ops.append({"op": f"Interleave(dim={self_.dim}, inverse={self_.inverse})", "full_layer_name": name,
                                      "layer": _layer_of(name), "input": {"dtype": str(tensor.dtype), "shape": list(tensor.shape)},
                                      "output": {"dtype": str(result.dtype), "shape": list(result.shape)}})
                return out
            return convert

        def set_param_wrapper(original):
            def set_param_for_module(model, target_name, param_value, *args, **kwargs):
                match = TARGET_KEY.search(target_name or "")
                if match:
                    value = param_value[0] if isinstance(param_value, list) else param_value
                    entry = {"target_name": target_name, "layer": int(match.group(1)), "dtype": str(value.dtype),
                             "shape": list(value.shape), "device": str(value.device), "class": type(value).__name__}
                    if int(match.group(1)) in trace.capture_layers:
                        entry["sha256"] = tensor_sha256(value)
                    trace.set_params.append(entry)
                return original(model, target_name, param_value, *args, **kwargs)
            return set_param_for_module

        def load_wrapper(original):
            def convert_and_load_state_dict_in_model(*args, **kwargs):
                result = original(*args, **kwargs)
                info = result[0] if isinstance(result, tuple) else result
                experts = lambda keys: sorted(str(k) for k in keys if "experts" in str(k))
                trace.loading = {"missing_expert_keys": experts(getattr(info, "missing_keys", ())),
                                 "unexpected_expert_keys": experts(getattr(info, "unexpected_keys", ())),
                                 "mismatched_expert_keys": experts(getattr(info, "mismatched_keys", ())),
                                 "conversion_errors": {str(k): str(v) for k, v in (getattr(info, "conversion_errors", {}) or {}).items()},
                                 "missing_keys_total": len(getattr(info, "missing_keys", ())),
                                 "unexpected_keys_total": len(getattr(info, "unexpected_keys", ()))}
                return result
            return convert_and_load_state_dict_in_model

        patch(cml, "spawn_materialize", spawn_wrapper)
        patch(cml.WeightTransform, "add_tensor", add_tensor_wrapper)
        patch(cml.Inkling2LoopDequantizeExperts, "convert", dequant_wrapper)
        patch(cml.Interleave, "convert", interleave_wrapper)
        patch(cml, "set_param_for_module", set_param_wrapper)
        patch(mu, "convert_and_load_state_dict_in_model", load_wrapper)
        return self

    def __exit__(self, *exc):
        self._stack.close()
        return False

    def summary(self):
        dequant = [c for c in self.ops if c["op"] == "Inkling2LoopDequantizeExperts"]
        interleave = [c for c in self.ops if c["op"].startswith("Interleave")]
        return {"dequantize_calls": len(dequant), "interleave_calls": len(interleave),
                "dequantize_layers": sorted({c["layer"] for c in dequant if c["layer"] is not None}),
                "expert_checkpoint_keys_cast": len(self.casts),
                "cast_plan": sorted({(c["checkpoint_dtype"], c["materialize_dtype"]) for c in self.casts}),
                "set_param_calls": len(self.set_params), "loading_report": self.loading}
