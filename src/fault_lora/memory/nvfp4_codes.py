"""NVFP4 expert codes of Inkling 2 Mini: unpack, pack, decode, and the code <-> cell-level map.

Source of the format and arithmetic (transformers 5.26.0, the version in .venv-inkling):
``transformers/core_model_loading.py``, class ``Inkling2LoopDequantizeExperts``
(``convert``), used for ``mlp.experts.w13_*`` / ``mlp.experts.w2_*`` by
``transformers/conversion_mapping.py`` (``mapping["inkling2_loop"]``), followed for
``gate_up_proj`` by ``Interleave(dim=1)`` (``core_model_loading.py``, class ``Interleave``).
The checkpoint's ``quant_method: modelopt`` is not a known transformers quantizer
(``quantizers/auto.py``, ``supports_quant_method``), so loading skips quantization and
dequantizes with that op.

- Two E2M1 codes per uint8, even element in the LOW nibble.
- Code c decodes to ``E2M1_VALUES[c]``: 0..7 = +0, 0.5, 1, 1.5, 2, 3, 4, 6; 8..15 the same negated.
- One float8_e4m3fn block scale per 16 consecutive values along the last axis.
- One factor per expert: ``amax / outer_scale_denominator`` (float32).
- value = (E2M1[c] * float(block_scale)) * factor, all float32, then cast to the param dtype.

Decode variants (Step 15c-fix). ``from_pretrained`` does not call the op on the checkpoint tensors as stored: the
loader (``core_model_loading.py`` ``convert_and_load_state_dict_in_model``, lines 1919-1951; the cast in
``_materialize_copy``, line 1466) first casts every source tensor to the param dtype (bf16): uint8 codes, fp8 block
scales, fp32 amax and fp32 denominator. The op then computes in float32 (lines 804-815). Measured on the real
checkpoint (HPC job 25885846): the runtime expert tensors of layers 0, 1, 19 are bit-identical to that, and our
earlier fp32-scale decode differed in 21-23% of elements by 1 bf16 ULP (logits max |diff| 2.37 over 20 prompts).

- ``sources_cast_to_param_dtype`` (DEFAULT): block scale, amax and denominator first rounded to the output dtype,
  then the op's float32 math, then the cast. Bit-identical to transformers 5.26.0 ``from_pretrained``. (The uint8
  codes survive the cast exactly; fp8 e4m3 scales are exact in bf16, so in bf16 only amax and the denominator
  actually round.)
- ``fp32_scales`` (old, only on request): the op on the stored fp32 amax / denominator, as Part 2 compared.

Faults act on the codes before decoding; the variant only changes how codes become weights.
- The checkpoint's ``w13`` rows interleave gate and up (row 2i = gate i, row 2i+1 = up i);
  transformers' ``gate_up_proj`` holds all gate rows, then all up rows.

Cell levels (decision D3): codes sorted by decoded value,
-6, -4, -3, -2, -1.5, -1, -0.5, -0, +0, +0.5, +1, +1.5, +2, +3, +4, +6 -> levels 0..15.
-0 (code 8) and +0 (code 0) are adjacent levels 7 and 8 and decode to equal values.
"""

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
BLOCK = 16
NUM_LEVELS = 16
# level l stores code LEVEL_TO_CODE[l]
LEVEL_TO_CODE = (15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7)
CODE_TO_LEVEL = tuple(LEVEL_TO_CODE.index(code) for code in range(16))
LEVEL_VALUES = tuple(E2M1_VALUES[code] for code in LEVEL_TO_CODE)
NEG_ZERO_LEVEL, POS_ZERO_LEVEL = CODE_TO_LEVEL[8], CODE_TO_LEVEL[0]


def _check_uint8(tensor, label):
    if tensor.dtype != torch.uint8:
        raise TypeError(f"{label} must be uint8, got {tensor.dtype}")


def unpack(packed):
    """uint8 [..., n] -> codes uint8 [..., 2n]; element 2j is the low nibble of byte j."""
    _check_uint8(packed, "packed")
    return torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(*packed.shape[:-1], 2 * packed.shape[-1])


def pack(codes):
    """codes uint8 [..., 2n] in 0..15 -> uint8 [..., n]; inverse of unpack."""
    _check_uint8(codes, "codes")
    if codes.shape[-1] % 2:
        raise ValueError("The last axis must hold an even number of codes")
    if codes.numel() and int(codes.max()) > 15:
        raise ValueError("Codes must be in 0..15")
    pairs = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4)


def codes_to_levels(codes):
    _check_uint8(codes, "codes")
    return torch.tensor(CODE_TO_LEVEL, dtype=torch.uint8, device=codes.device)[codes.long()]


def levels_to_codes(levels):
    _check_uint8(levels, "levels")
    if levels.numel() and int(levels.max()) >= NUM_LEVELS:
        raise ValueError("Levels must be in 0..15")
    return torch.tensor(LEVEL_TO_CODE, dtype=torch.uint8, device=levels.device)[levels.long()]


DECODE_TRANSFORMERS = "sources_cast_to_param_dtype"
DECODE_FP32_SCALES = "fp32_scales"
DECODE_VARIANTS = {
    DECODE_TRANSFORMERS: "block scale, amax and outer-scale denominator rounded to the output dtype first (as transformers "
                         "5.26.0's loader casts them), then (E2M1*block_scale)*(amax/den) in float32, one final cast",
    DECODE_FP32_SCALES: "OLD: (E2M1*block_scale)*(amax/den) in float32 on the stored fp32 amax / denominator, one final cast; "
                        "differs from transformers' from_pretrained by up to 1 bf16 ULP",
}
DEFAULT_DECODE = DECODE_TRANSFORMERS


def check_decode(decode):
    decode = DEFAULT_DECODE if decode is None else decode
    if decode not in DECODE_VARIANTS:
        raise ValueError(f"Unknown decode variant {decode!r}; choose one of {sorted(DECODE_VARIANTS)}")
    return decode


def decode_record(decode=None):
    """What run records store about the decode."""
    decode = check_decode(decode)
    return {"variant": decode, "default": decode == DEFAULT_DECODE, "description": DECODE_VARIANTS[decode]}


def decode_scales(block_scale, amax, outer_scale_denominator, dtype=torch.bfloat16, decode=None):
    """(block scale, expert factor) as float32, exactly as the decode variant uses them."""
    if check_decode(decode) == DECODE_TRANSFORMERS:
        block_scale, amax, outer_scale_denominator = (t.to(dtype) for t in (block_scale, amax, outer_scale_denominator))
    return block_scale.float(), amax.float() / outer_scale_denominator.float()


def expert_factor(amax, outer_scale_denominator, dtype=torch.bfloat16, decode=None):
    if check_decode(decode) == DECODE_TRANSFORMERS:
        amax, outer_scale_denominator = amax.to(dtype), outer_scale_denominator.to(dtype)
    return amax.float() / outer_scale_denominator.float()


def decode_codes(codes, block_scale, amax, outer_scale_denominator, dtype=torch.bfloat16, *, experts_per_chunk=8, decode=None):
    """codes [E, R, C] uint8 -> [E, R, C] ``dtype``, with transformers' arithmetic and order of operations.

    ``decode``: None / DEFAULT_DECODE (bit-identical to from_pretrained) or DECODE_FP32_SCALES (old, explicit only).
    """
    _check_uint8(codes, "codes")
    num_experts, rows, columns = codes.shape
    if tuple(block_scale.shape) != (num_experts, rows, columns // BLOCK) or columns % BLOCK:
        raise ValueError(f"Block scale shape {tuple(block_scale.shape)} does not fit codes {tuple(codes.shape)}")
    if tuple(amax.shape) != (num_experts,) or outer_scale_denominator.numel() != 1:
        raise ValueError("amax must be [num_experts] and the outer scale denominator a single value")
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=codes.device)
    scales, factor = decode_scales(block_scale, amax, outer_scale_denominator, dtype, decode)
    output = torch.empty(num_experts, rows, columns, dtype=dtype, device=codes.device)
    for start in range(0, num_experts, experts_per_chunk):
        experts = slice(start, start + experts_per_chunk)
        scale = scales[experts]
        values = table[codes[experts].long()].view(*scale.shape, BLOCK) * scale[..., None]
        values = values * factor[experts, None, None, None]
        output[experts] = values.reshape(-1, rows, columns).to(dtype)
    return output


def decode_packed(packed, block_scale, amax, outer_scale_denominator, dtype=torch.bfloat16, *, decode=None):
    return decode_codes(unpack(packed), block_scale, amax, outer_scale_denominator, dtype, decode=decode)


def deinterleave_gate_up(tensor):
    """Checkpoint w13 row order (gate/up alternating) -> transformers gate_up_proj (gates, then ups); dim 1."""
    e, rows, columns = tensor.shape
    return tensor.reshape(e, rows // 2, 2, columns).transpose(1, 2).reshape(e, rows, columns).contiguous()


def interleave_gate_up(tensor):
    """Inverse of deinterleave_gate_up."""
    e, rows, columns = tensor.shape
    return tensor.reshape(e, 2, rows // 2, columns).transpose(1, 2).reshape(e, rows, columns).contiguous()


def code_statistics(codes):
    """Histogram of the 16 codes (by code and by level), +/-0 share, and boundary-level share."""
    _check_uint8(codes, "codes")
    counts = torch.bincount(codes.reshape(-1).long(), minlength=16)
    total = int(counts.sum())
    by_level = [int(counts[LEVEL_TO_CODE[level]]) for level in range(NUM_LEVELS)]
    return {"cells": total, "code_counts": [int(c) for c in counts], "level_counts": by_level,
            "level_values": list(LEVEL_VALUES),
            "share_neg_zero": int(counts[8]) / total, "share_pos_zero": int(counts[0]) / total,
            "share_any_zero": (int(counts[0]) + int(counts[8])) / total,
            "share_level0": by_level[0] / total, "share_level15": by_level[-1] / total}
