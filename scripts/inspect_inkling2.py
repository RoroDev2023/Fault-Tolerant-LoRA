"""Inspect Inkling 2 Mini's architecture without downloading weights (Step 15a).

Run with .venv-inkling (transformers >= 5.24). Downloads only config / tokenizer /
processor / index / quant-config files and the model card, reads the safetensors
HEADERS through HTTP range requests (no tensor data), and builds the model on the
meta device. Writes:

  results/inkling2/architecture.json        every tensor, group totals, loop split, checkpoint dtypes
  configs/inkling2_mini_inventory.json      the counts that scripts/estimate_fault_rate.py reads

Usage: .venv-inkling/bin/python scripts/inspect_inkling2.py [--revision SHA]
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # main on 2026-12-06
METADATA_FILES = ("config.json", "generation_config.json", "processor_config.json", "tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "chat_template.jinja", "model.safetensors.index.json", "hf_quant_config.json", "README.md")
WEIGHT_FILE = "model-00001-of-00001.safetensors"
MTP_FILE = "mtp.safetensors"

GROUPS = ("attention_projections", "moe_experts", "moe_router", "dense_mlp", "norms", "token_embedding", "lm_head",
          "vision_tower", "multimodal_projector", "other")
NON_TEXT_GROUPS = ("vision_tower", "multimodal_projector")
SCOPE_GROUPS = ("attention_projections", "moe_experts", "moe_router", "dense_mlp")

ATTENTION_HF = {r"self_attn\.q_proj\.linear\.weight$": "q", r"self_attn\.k_proj\.linear\.weight$": "k",
                r"self_attn\.v_proj\.linear\.weight$": "v", r"self_attn\.o_proj\.linear\.weight$": "o",
                r"self_attn\.o_proj\.gate_proj\.weight$": "output_gate", r"self_attn\.sink_proj\.weight$": "attention_sink",
                r"self_attn\.relative_position_bias\.linear\.weight$": "relative_state"}
ATTENTION_CKPT = {r"attn\.wq_du\.weight$": "q", r"attn\.wk_dv\.weight$": "k", r"attn\.wv_dv\.weight$": "v", r"attn\.wo_ud\.weight$": "o",
                  r"attn\.gate_attn\.weight$": "output_gate", r"attn\.attn_sink_proj\.weight$": "attention_sink",
                  r"attn\.wr_du\.weight$": "relative_state"}


def classify_hf(name):
    """(group, role) for a parameter of the transformers Inkling2LoopForConditionalGeneration."""
    if name.startswith("model.vision_tower.merger."):
        return "multimodal_projector", "merger"
    if name.startswith("model.vision_tower."):
        return "vision_tower", "vision"
    if name.startswith("lm_head."):
        return "lm_head", "lm_head"
    if name == "model.language_model.embed_tokens.weight":
        return "token_embedding", "embedding"
    if ".mlp.experts." in name:
        return "moe_experts", name.rsplit(".", 1)[1]
    if name.endswith(".mlp.gate.weight"):
        return "moe_router", "router"
    if ".mlp.shared_expert" in name or ".mlp.dense" in name:
        return "dense_mlp", "dense"
    for pattern, role in ATTENTION_HF.items():
        if re.search(pattern, name):
            return "attention_projections", role
    if "layernorm" in name or name.endswith("embed_norm.weight") or name.endswith("language_model.norm.weight") or name.endswith(".norm.scale"):
        return "norms", "norm"
    return "other", other_role(name)


def classify_ckpt(name):
    """(group, role) for a tensor name in the official checkpoint (model.llm.* / model.visual.*)."""
    if name.startswith("model.visual.proj_"):
        return "multimodal_projector", "merger"
    if name.startswith("model.visual."):
        return "vision_tower", "vision"
    if name == "model.llm.unembed.weight":
        return "lm_head", "lm_head"
    if name == "model.llm.embed.weight":
        return "token_embedding", "embedding"
    if ".mlp.experts." in name:
        suffix = name.rsplit(".", 1)[1]
        return "moe_experts", "weight" if suffix in ("w13_weight", "w2_weight") else "quant_" + suffix.split("_weight_", 1)[1]
    if name.endswith(".mlp.gate.weight"):
        return "moe_router", "router"
    if name.endswith(".mlp.gate.bias"):
        return "moe_router", "router_bias_buffer"
    for pattern, role in ATTENTION_CKPT.items():
        if re.search(pattern, name):
            return "attention_projections", role
    if re.search(r"(_norm\.weight|^model\.llm\.norm\.weight|l2_clip\.scale)$", name):
        return "norms", "norm"
    return "other", other_role(name)


def other_role(name):
    if "message_gate" in name or ".controllers." in name:
        return "loop_message_gate"
    if "sconv" in name or "convolution" in name:
        return "short_convolution"
    if name.endswith(".query") or "attn_res." in name or "middle_cycle_cross_pass" in name:
        return "attention_residual_query"
    if "relative_position_bias.proj" in name or "rel_logits_proj.proj" in name:
        return "relative_position_table"
    raise ValueError(f"Unclassified tensor: {name}")


def layer_index(name):
    match = re.search(r"(?:language_model|llm)\.layers\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def placement(index, text_config):
    if index is None:
        return "outside_layers"
    start, end = text_config.loop_layer_index_start, text_config.loop_layer_index_end
    return "pre_loop" if index < start else ("looped" if index < end else "post_loop")


def sha256_bytes(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download_metadata(revision, directory):
    from huggingface_hub import hf_hub_download

    paths = {}
    for filename in METADATA_FILES:
        paths[filename] = Path(hf_hub_download(REPO_ID, filename, revision=revision, local_dir=directory))
    return paths


def read_headers(revision):
    """Tensor dtype/shape from safetensors headers (range requests only)."""
    from huggingface_hub import get_safetensors_metadata, parse_safetensors_file_metadata

    repo = get_safetensors_metadata(REPO_ID, revision=revision)
    if set(repo.files_metadata) != {WEIGHT_FILE}:
        raise ValueError(f"Unexpected weight files: {sorted(repo.files_metadata)}")
    main = {name: {"dtype": t.dtype, "shape": list(t.shape)} for name, t in repo.files_metadata[WEIGHT_FILE].tensors.items()}
    mtp = parse_safetensors_file_metadata(REPO_ID, MTP_FILE, revision=revision)
    side = {name: {"dtype": t.dtype, "shape": list(t.shape)} for name, t in mtp.tensors.items()}
    return main, side


def quant_formats(quant_config):
    """Checkpoint tensor name -> compute format from hf_quant_config.json parameter groups."""
    formats = {}
    for group in quant_config["model"]["parameter_groups"]:
        for name in group["tensors"]:
            formats[name] = {"compute_dtype": group["compute_dtype"], "output_dtype": group["output_dtype"],
                             "weight_block_shape": group.get("weight_block_shape"), "weight_transform": group.get("weight_transform")}
    return formats


def build_meta_model(config_dir):
    import torch
    from transformers import AutoConfig, Inkling2LoopForConditionalGeneration

    config = AutoConfig.from_pretrained(config_dir)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(config)
    return config, model


def hf_inventory(model, text_config):
    rows = []
    for name, param in model.named_parameters():
        group, role = classify_hf(name)
        index = layer_index(name)
        rows.append({"name": name, "shape": list(param.shape), "numel": param.numel(), "ndim": param.dim(), "group": group, "role": role,
                     "layer": index, "placement": placement(index, text_config),
                     "visits_per_token": text_config.loop_num_passes if placement(index, text_config) == "looped" else 1})
    buffers = [{"name": n, "shape": list(b.shape), "numel": b.numel()} for n, b in model.named_buffers()
               if n.startswith("model.language_model.")]
    return rows, buffers


def ckpt_inventory(header, formats, text_config):
    rows = []
    for name, info in sorted(header.items()):
        group, role = classify_ckpt(name)
        elements = math.prod(info["shape"])
        fmt = formats.get(name, {}).get("compute_dtype")
        # NVFP4 weights are two 4-bit values per uint8 byte
        logical = 2 * elements if (role == "weight" and fmt == "nvfp4" and info["dtype"] == "U8") else (elements if not role.startswith("quant_") else 0)
        index = layer_index(name)
        rows.append({"name": name, "dtype": info["dtype"], "shape": info["shape"], "stored_elements": elements,
                     "stored_bytes": elements * {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}[info["dtype"]],
                     "logical_params": logical, "quant_format": fmt, "group": group, "role": role, "layer": index,
                     "placement": placement(index, text_config),
                     "has_scale_tensor": (name + "_scale") in header if role == "weight" else None})
    return rows


def totals(rows, key):
    out = {group: {"params": 0, "tensors": 0} for group in GROUPS}
    for row in rows:
        if row[key]:
            out[row["group"]]["params"] += row[key]
            out[row["group"]]["tensors"] += 1
    return out


def summarize(config, model, header, mtp_header, formats):
    text = config.text_config
    hf_rows, buffers = hf_inventory(model, text)
    ck_rows = ckpt_inventory(header, formats, text)
    hf_totals = totals(hf_rows, "numel")
    total = sum(r["numel"] for r in hf_rows)
    text_rows = [r for r in hf_rows if r["group"] not in NON_TEXT_GROUPS]
    loop = defaultdict(lambda: {"params": 0, "tensors": 0, "layers": set()})
    for r in text_rows:
        loop[r["placement"]]["params"] += r["numel"]
        loop[r["placement"]]["tensors"] += 1
        if r["layer"] is not None:
            loop[r["placement"]]["layers"].add(r["layer"])
    loop = {k: {"params": v["params"], "tensors": v["tensors"], "layers": sorted(v["layers"])} for k, v in loop.items()}
    layer_types = [type(layer).__name__ for layer in model.model.language_model.layers]

    experts = [r for r in hf_rows if r["group"] == "moe_experts"]
    e, k = text.n_routed_experts, text.num_experts_per_tok
    expert_params = sum(r["numel"] for r in experts)
    looped_expert = sum(r["numel"] for r in experts if r["placement"] == "looped")
    non_expert_text = sum(r["numel"] for r in text_rows if r["group"] != "moe_experts")
    embed = hf_totals["token_embedding"]["params"]
    looped_non_expert = sum(r["numel"] for r in text_rows if r["placement"] == "looped" and r["group"] != "moe_experts")
    active_single = non_expert_text + expert_params * k / e
    per_extra_pass = looped_non_expert + looped_expert * k / e
    active = {
        "convention": "text path (lm_head always included; 'excl_embedding' drops only the token embedding); experts counted at "
                      "num_experts_per_tok / n_routed_experts; 'active' counts each physical layer once, 'effective' counts looped "
                      "layers once per pass",
        "active_params_incl_embedding": active_single,
        "active_params_excl_embedding": active_single - embed,
        "extra_active_per_additional_loop_pass": per_extra_pass,
        "effective_active_params_incl_embedding": active_single + (text.loop_num_passes - 1) * per_extra_pass,
        "effective_active_params_excl_embedding": active_single - embed + (text.loop_num_passes - 1) * per_extra_pass,
    }

    def scope(groups, rows=text_rows):
        chosen = [r for r in rows if r["group"] in groups]
        return {"num_weights": sum(r["numel"] for r in chosen), "num_tensors": len(chosen)}

    other_2d = [r for r in text_rows if r["group"] == "other" and r["ndim"] >= 2]
    expert_tensors = [r for r in hf_rows if r["group"] == "moe_experts"]
    scopes = {
        "text_matrices": {
            "description": "Default fault scope: every 2-D/3-D weight matrix of the text path in attention, MoE experts, MoE router "
                           "and dense MLP (none in this model). Vision tower, projector, embedding, lm_head, norms and other "
                           "small tensors excluded.",
            **scope(SCOPE_GROUPS),
            "components": {g: scope((g,)) for g in SCOPE_GROUPS},
            "num_expert_matrices_if_split_per_expert": len(expert_tensors) * e,
        },
        "token_embedding": {"description": "model.language_model.embed_tokens.weight (vocab_size rows)", **scope(("token_embedding",))},
        "lm_head": {"description": "lm_head.weight, unpadded_vocab_size rows (the checkpoint pads to vocab_size; padded rows dropped on load)",
                    **scope(("lm_head",))},
        "other_text_matrices": {"description": "Other >=2-D text-path tensors, not in the default scope: loop message gates, short "
                                               "convolution kernels and weight projections, relative position tables, attention-residual queries",
                                "num_weights": sum(r["numel"] for r in other_2d), "num_tensors": len(other_2d),
                                "by_role": {role: sum(r["numel"] for r in other_2d if r["role"] == role) for role in sorted({r["role"] for r in other_2d})}},
    }

    ck_by_dtype = Counter()
    ck_bytes_by_dtype = Counter()
    for r in ck_rows:
        ck_by_dtype[r["dtype"]] += r["stored_elements"]
        ck_bytes_by_dtype[r["dtype"]] += r["stored_bytes"]
    ck_group_dtypes = defaultdict(Counter)
    for r in ck_rows:
        ck_group_dtypes[r["group"]][f"{r['dtype']}:{r['role']}"] += r["stored_elements"]
    expert_formats = {}
    for r in ck_rows:
        if r["group"] == "moe_experts" and r["role"] == "weight":
            expert_formats.setdefault(r["quant_format"], {"layers": set(), "dtype": r["dtype"], "shapes": set()})
            expert_formats[r["quant_format"]]["layers"].add(r["layer"])
            expert_formats[r["quant_format"]]["shapes"].add(f"{r['name'].rsplit('.', 1)[1]} {r['dtype']} {r['shape']}")
    for fmt, entry in expert_formats.items():
        entry["layers"] = sorted(entry["layers"])
        entry["shapes"] = sorted(entry["shapes"])
        entry["companion_tensors"] = sorted({f"{r['role']} {r['dtype']} {r['shape']}" for r in ck_rows
                                             if r["group"] == "moe_experts" and r["role"] != "weight" and r["layer"] in entry["layers"]})
        entry["quant_config"] = next(formats[r["name"]] for r in ck_rows if r["role"] == "weight" and r["quant_format"] == fmt)
    non_expert_weights = [r for r in ck_rows if r["group"] != "moe_experts" and r["role"] not in ("router_bias_buffer",)]
    ck_logical = sum(r["logical_params"] for r in ck_rows)

    return {
        "repo": REPO_ID,
        "config_summary": {
            "architectures": config.architectures, "model_type": config.model_type,
            "num_hidden_layers": text.num_hidden_layers, "hidden_size": text.hidden_size, "vocab_size": text.vocab_size,
            "unpadded_vocab_size": text.unpadded_vocab_size, "n_routed_experts": e, "num_experts_per_tok": k,
            "n_shared_experts": 0, "moe_intermediate_size": text.moe_intermediate_size,
            "loop_layer_index_start": text.loop_layer_index_start, "loop_layer_index_end": text.loop_layer_index_end,
            "loop_num_passes": text.loop_num_passes, "total_layer_visits": text.total_num_hidden_layers,
            "layer_types": text.layer_types, "layer_classes": layer_types,
            "quantization_config": getattr(config, "quantization_config", None),
        },
        "hf_model": {
            "class": type(model).__name__, "total_params": total,
            "text_path_params": sum(r["numel"] for r in text_rows),
            "group_totals": hf_totals,
            "lm_head_tied_to_embedding": model.lm_head.weight is model.model.language_model.embed_tokens.weight,
            "loop_split_text_path": loop,
            "expert_storage": {
                "layout": "fused 3-D per layer: gate_up_proj [num_experts, 2*moe_intermediate, hidden] and down_proj "
                          "[num_experts, hidden, moe_intermediate]",
                "example_shapes": {r["name"].rsplit(".", 1)[1]: r["shape"] for r in experts[:2]},
                "tensors": len(experts), "experts_per_layer": e, "experts_active_per_token": k,
                "params_per_expert_per_layer": sum(r["numel"] for r in experts[:2]) // e,
            },
            "active_params": active,
            "router_buffers": [b for b in buffers if "e_score_correction_bias" in b["name"]][:1] + [{"count": sum("e_score_correction_bias" in b["name"] for b in buffers)}],
            "parameters": hf_rows,
        },
        "budget_scopes": scopes,
        "checkpoint": {
            "file": WEIGHT_FILE, "tensors": len(ck_rows), "elements_by_dtype": dict(ck_by_dtype), "bytes_by_dtype": dict(ck_bytes_by_dtype),
            "total_bytes": sum(ck_bytes_by_dtype.values()), "logical_params_excluding_quant_scales": ck_logical,
            "logical_minus_hf_model_params": ck_logical - total,
            "logical_minus_hf_model_note": "lm_head rows padded to vocab_size in the checkpoint, plus mlp.gate.bias (a buffer, "
                                           "e_score_correction_bias, in transformers)",
            "lm_head_padding_params": (text.vocab_size - text.unpadded_vocab_size) * text.hidden_size,
            "router_bias_buffer_params": sum(r["stored_elements"] for r in ck_rows if r["role"] == "router_bias_buffer"),
            "group_dtype_elements": {g: dict(c) for g, c in ck_group_dtypes.items()},
            "expert_formats": expert_formats,
            "non_expert_weight_dtypes": dict(Counter(r["dtype"] for r in non_expert_weights)),
            "non_expert_tensors_with_scale": sum(bool(r["has_scale_tensor"]) for r in non_expert_weights),
            "fp8_or_fp4_scale_per_quantized_weight": all(r["has_scale_tensor"] for r in ck_rows if r["group"] == "moe_experts" and r["role"] == "weight"),
            "tensors": ck_rows,
            "mtp_file": {"file": MTP_FILE, "tensors": len(mtp_header), "dtypes": dict(Counter(v["dtype"] for v in mtp_header.values())),
                         "params": sum(math.prod(v["shape"]) for v in mtp_header.values()),
                         "note": "multi-token-prediction head; not loaded by the transformers Inkling2Loop classes"},
        },
    }


def fmt(n):
    return f"{n / 1e9:.3f}B" if n >= 1e8 else f"{n / 1e6:.2f}M"


def render(report):
    hf, ck, scopes = report["hf_model"], report["checkpoint"], report["budget_scopes"]
    cs = report["config_summary"]
    lines = [f"{report['repo']} @ {report['revision']}  ({hf['class']}, transformers {report['transformers_version']})", "",
             f"{'group':<24}{'params':>16}{'tensors':>9}"]
    for group, item in hf["group_totals"].items():
        lines.append(f"{group:<24}{item['params']:>16,}{item['tensors']:>9}")
    lines += [f"{'TOTAL':<24}{hf['total_params']:>16,}", f"{'text path only':<24}{hf['text_path_params']:>16,}", "",
              f"lm_head tied to embedding: {hf['lm_head_tied_to_embedding']}",
              f"Loop: layers {cs['loop_layer_index_start']}..{cs['loop_layer_index_end'] - 1} run {cs['loop_num_passes']}x; "
              f"{cs['total_layer_visits']} layer visits from {cs['num_hidden_layers']} layers"]
    for key in ("pre_loop", "looped", "post_loop", "outside_layers"):
        item = hf["loop_split_text_path"].get(key)
        if item:
            lines.append(f"  {key:<15}{item['params']:>16,} params  layers {item['layers'] or '-'}")
    es = hf["expert_storage"]
    lines += [f"Experts: {es['layout']}", f"  {es['experts_per_layer']} per layer, {es['experts_active_per_token']} active per token, "
              f"{es['tensors']} fused tensors, {es['params_per_expert_per_layer']:,} params per expert per layer"]
    a = hf["active_params"]
    lines.append(f"Active params (excl. embedding): {fmt(a['active_params_excl_embedding'])}; "
                 f"+{fmt(a['extra_active_per_additional_loop_pass'])} per extra pass -> effective {fmt(a['effective_active_params_excl_embedding'])}")
    lines += ["", "Checkpoint (headers only):", f"  elements by dtype: {ck['elements_by_dtype']}", f"  total bytes {ck['total_bytes']:,}"]
    for fmt_name, entry in ck["expert_formats"].items():
        lines.append(f"  experts {fmt_name}: layers {entry['layers'][0]}..{entry['layers'][-1]}  {'; '.join(entry['shapes'])}")
        lines.append(f"    + {'; '.join(entry['companion_tensors'])}")
    lines.append(f"  non-expert weights: {ck['non_expert_weight_dtypes']}, with scale tensors: {ck['non_expert_tensors_with_scale']}")
    lines += ["", "Budget scopes:"]
    for name, item in scopes.items():
        lines.append(f"  {name:<22}{item['num_weights']:>16,} weights in {item['num_tensors']} tensors")
    return "\n".join(lines)


def inventory(report):
    """The committed subset that the budget estimate reads (no transformers needed there)."""
    hf = report["hf_model"]
    return {"model": "inkling2-mini", "repo": report["repo"], "revision": report["revision"],
            "generated_by": "scripts/inspect_inkling2.py", "transformers_version": report["transformers_version"],
            "config_sha256": report["config_sha256"],
            "total_params": hf["total_params"], "text_path_params": hf["text_path_params"],
            "group_totals": {g: v["params"] for g, v in hf["group_totals"].items()},
            "loop": {k: report["config_summary"][k] for k in ("loop_layer_index_start", "loop_layer_index_end", "loop_num_passes", "total_layer_visits")},
            "loop_split_text_path": {k: v["params"] for k, v in hf["loop_split_text_path"].items()},
            "budget_scopes": report["budget_scopes"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--hf-dir", default="results/inkling2/hf_files", help="Where the metadata files are downloaded.")
    parser.add_argument("--out", default="results/inkling2/architecture.json")
    parser.add_argument("--inventory", default="configs/inkling2_mini_inventory.json")
    args = parser.parse_args(argv)
    import transformers

    hf_dir = PROJECT_ROOT / args.hf_dir
    paths = download_metadata(args.revision, hf_dir)
    header, mtp_header = read_headers(args.revision)
    index = json.loads(paths["model.safetensors.index.json"].read_text())
    if set(index["weight_map"]) != set(header):
        raise ValueError("Index weight_map and safetensors header list different tensors")
    formats = quant_formats(json.loads(paths["hf_quant_config.json"].read_text()))
    config, model = build_meta_model(hf_dir)
    report = summarize(config, model, header, mtp_header, formats)
    report.update({"revision": args.revision, "transformers_version": transformers.__version__,
                   "config_sha256": sha256_bytes(paths["config.json"]),
                   "downloaded_files": {name: {"sha256": sha256_bytes(p), "bytes": p.stat().st_size} for name, p in paths.items()},
                   "official_checkpoints": [WEIGHT_FILE + " (NVFP4/MXFP8 experts, BF16 elsewhere)", MTP_FILE + " (BF16 MTP head)"]})
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    (PROJECT_ROOT / args.inventory).write_text(json.dumps(inventory(report), indent=2) + "\n")
    text = render(report)
    (out.parent / "architecture_summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nWrote {args.out}, {args.inventory}")
    return report


if __name__ == "__main__":
    sys.exit(main() and 0)
