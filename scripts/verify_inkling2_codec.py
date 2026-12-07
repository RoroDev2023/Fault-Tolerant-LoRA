"""Step 15b: check the NVFP4 codec against transformers on real range-read expert tensors.

For each layer in the slice file: decode w13 and w2 with fault_lora.memory.nvfp4_codes and with
transformers' own loading ops (Inkling2LoopDequantizeExperts, then Interleave(dim=1) for
gate_up_proj), compare bitwise in bfloat16, and record the code statistics.

Step 15c-fix: two comparisons per tensor. The default decode against the op on the sources cast to bf16 first (what
from_pretrained's loader hands the op), and the old fp32_scales decode against the op on the stored tensors (Part 2's
comparison).

Usage: .venv-inkling/bin/python scripts/verify_inkling2_codec.py results/inkling2/checkpoint_slices/layers00_experts.safetensors
"""

import argparse
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave  # noqa: E402

from fault_lora.memory import nvfp4_codes as nv  # noqa: E402


def compare(slices, layer, which):
    prefix = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    packed, scale, amax, denominator = (slices.get_tensor(prefix + s) for s in ("", "_scale", "_amax", "_outer_scale_denominator"))
    op = lambda *t: Inkling2LoopDequantizeExperts().convert(dict(zip("wsad", t)), list("wsad"), ["out"])["out"]
    ref = op(*(t.to(torch.bfloat16) for t in (packed, scale, amax, denominator)))      # as from_pretrained's loader feeds it
    ours = nv.decode_packed(packed, scale, amax, denominator, torch.bfloat16)
    ref_stored = op(packed, scale, amax, denominator)
    old = nv.decode_packed(packed, scale, amax, denominator, torch.bfloat16, decode=nv.DECODE_FP32_SCALES)
    if which == "w13":
        ref, ref_stored = (Interleave(dim=1).convert({"x": t}, ["x"], ["y"])["y"] for t in (ref, ref_stored))
        ours, old = nv.deinterleave_gate_up(ours), nv.deinterleave_gate_up(old)
    diff = (ours.float() - ref.float()).abs()
    codes = nv.unpack(packed)
    return {
        "hf_name": "gate_up_proj" if which == "w13" else "down_proj",
        "packed_shape": list(packed.shape), "decoded_shape": list(ours.shape), "dtype": str(ours.dtype),
        "decode": nv.DEFAULT_DECODE,
        "bit_identical_bf16": bool(torch.equal(ours.view(torch.int16), ref.view(torch.int16))),
        "fp32_scales_vs_op_on_stored_bit_identical_bf16": bool(torch.equal(old.view(torch.int16), ref_stored.view(torch.int16))),
        "max_abs_difference": float(diff.max()), "nan_count": int(torch.isnan(ours).sum()),
        "decoded_abs_max": float(ours.float().abs().max()),
        "outer_scale_denominator": float(denominator.reshape(-1)[0]),
        "amax_range": [float(amax.min()), float(amax.max())],
        "block_scale_range": [float(scale.float().min()), float(scale.float().max())],
        "pack_round_trip": bool(torch.equal(nv.pack(codes), packed)),
        "codes": nv.code_statistics(codes),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("slices")
    parser.add_argument("--out", default="results/inkling2/codec_check.json")
    args = parser.parse_args(argv)
    path = Path(args.slices)
    with safe_open(str(path), framework="pt") as slices:
        layers = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in slices.keys()})
        report = {"slices": str(path), "transformers_reference": "transformers/core_model_loading.py Inkling2LoopDequantizeExperts.convert "
                                                                  "(+ Interleave(dim=1) for gate_up_proj)", "layers": {}}
        for layer in layers:
            report["layers"][str(layer)] = {which: compare(slices, layer, which) for which in ("w13", "w2")}
    for layer, item in report["layers"].items():
        total = [sum(item[w]["codes"]["level_counts"][lv] for w in item) for lv in range(16)]
        cells = sum(total)
        item["combined"] = {"cells": cells, "level_counts": total,
                            "share_neg_zero": total[nv.NEG_ZERO_LEVEL] / cells, "share_pos_zero": total[nv.POS_ZERO_LEVEL] / cells,
                            "share_level0": total[0] / cells, "share_level15": total[15] / cells}
    out = PROJECT_ROOT / args.out
    out.write_text(json.dumps(report, indent=1) + "\n")
    for layer, item in report["layers"].items():
        for which in ("w13", "w2"):
            r = item[which]
            print(f"layer {layer} {which} -> {r['hf_name']} {r['decoded_shape']}: bit-identical bf16 {r['bit_identical_bf16']}, "
                  f"max |diff| {r['max_abs_difference']}, pack round trip {r['pack_round_trip']}")
        c = item["combined"]
        print(f"layer {layer} codes by level (values {list(nv.LEVEL_VALUES)}):")
        for lv, n in enumerate(c["level_counts"]):
            print(f"  L{lv:>2} {nv.LEVEL_VALUES[lv]:>5}: {n:>12,}  {n / c['cells']:.4%}")
        print(f"  -0 {c['share_neg_zero']:.4%}, +0 {c['share_pos_zero']:.4%}, L0 {c['share_level0']:.4%}, L15 {c['share_level15']:.4%} of {c['cells']:,} cells")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
