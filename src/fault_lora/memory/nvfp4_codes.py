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


def expert_factor(amax, outer_scale_denominator):
    return amax.float() / outer_scale_denominator.float()


def decode_codes(codes, block_scale, amax, outer_scale_denominator, dtype=torch.bfloat16, *, experts_per_chunk=8):
    """codes [E, R, C] uint8 -> [E, R, C] ``dtype``, with transformers' arithmetic and order of operations."""
    _check_uint8(codes, "codes")
    num_experts, rows, columns = codes.shape
    if tuple(block_scale.shape) != (num_experts, rows, columns // BLOCK) or columns % BLOCK:
        raise ValueError(f"Block scale shape {tuple(block_scale.shape)} does not fit codes {tuple(codes.shape)}")
    if tuple(amax.shape) != (num_experts,) or outer_scale_denominator.numel() != 1:
        raise ValueError("amax must be [num_experts] and the outer scale denominator a single value")
    table = torch.tensor(E2M1_VALUES, device=codes.device)
    factor = expert_factor(amax, outer_scale_denominator)
    output = torch.empty(num_experts, rows, columns, dtype=dtype, device=codes.device)
    for start in range(0, num_experts, experts_per_chunk):
        experts = slice(start, start + experts_per_chunk)
        scale = block_scale[experts].float()
        values = table[codes[experts].long()].view(*scale.shape, BLOCK) * scale[..., None]
        values = values * factor[experts, None, None, None]
        output[experts] = values.reshape(-1, rows, columns).to(dtype)
    return output


def decode_packed(packed, block_scale, amax, outer_scale_denominator, dtype=torch.bfloat16):
    return decode_codes(unpack(packed), block_scale, amax, outer_scale_denominator, dtype)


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
