"""Step 15c-fix: why does our NVFP4 decode differ from the expert tensors from_pretrained produced (01 load check)?

Does not change the decoder. On one GPU (hpc/01b_decode_diag.sbatch):
 a. load the model with from_pretrained exactly as 01 does (H.load_model) while LoaderTrace records the loading path;
    report the runtime expert tensors of the traced layers (names, shapes, dtypes, devices, bf16 / fp32 / quantized)
    and whether each still equals what the loader handed to the model;
 b. report the conversion code that actually ran (op calls, the cast dtype of every checkpoint tensor, file + line of
    each statement, and the dtype of every intermediate of the op, from a re-run on its received inputs);
 c. decode the same tensors with every math variant x layout and compare each against the runtime tensor;
 d. write the closest variant into all 20 NVFP4 layers and repeat the 20-prompt logit comparison (and the same for
    our current decode, as a same-job baseline);
 e. write RESULTS_DIR/inkling2/diag/decode_diag.json and print a summary ending in "DIAG DONE".

Usage: python scripts/diag_inkling2_decode.py [--layers 0,1,19] [--skip-logits]
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

from fault_lora.evaluation import inkling2_decode_diag as D  # noqa: E402
from fault_lora.evaluation import inkling2_hpc as H  # noqa: E402
from fault_lora.memory import inkling2_faults as ik  # noqa: E402


def checkpoint_inputs(source, layer, which, device):
    scale, amax, denominator = source.scales(layer, which)
    return tuple(t.to(device) for t in (source.packed(layer, which), scale, amax, denominator))


@torch.no_grad()
def write_variant(model, source, math, layouts, device, layers):
    """Decode every NVFP4 expert tensor with one variant and copy it into the model (as 01 does with ours)."""
    for layer in layers:
        params = ik.expert_parameters(model, layer)
        for which in ik.TENSORS:
            packed, scale, amax, denominator = checkpoint_inputs(source, layer, which, device)
            value = D.apply_layout(layouts[which], D.decode_variant(math, packed, scale, amax, denominator, params[which].dtype))
            if value.shape != params[which].shape:
                raise ValueError(f"layer {layer} {which}: {math}|{layouts[which]} gives {tuple(value.shape)}, "
                                 f"param {tuple(params[which].shape)}")
            params[which].copy_(value)
            del value


def trace_report(trace, layers):
    ops = [c for c in trace.ops if c.get("layer") in layers]
    casts = [c for c in trace.casts if D._layer_of(c["checkpoint_key"]) in layers]
    return {"summary": trace.summary(), "casts_traced_layers": casts, "op_calls_traced_layers": ops,
            "set_param_traced_layers": [s for s in trace.set_params if s["layer"] in layers],
            "received_input_dtypes": {f"layer{k[0]:02d}.{k[1]}": v["dtypes"] for k, v in trace.received.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--layers", default="0,1,19", help="layers to trace and compare (NVFP4 layers 0-19)")
    parser.add_argument("--skip-logits", action="store_true", help="skip part d")
    parser.add_argument("--out", default=None, help="default: $RESULTS_DIR/inkling2/diag/decode_diag.json")
    args = parser.parse_args(argv)
    layers = tuple(int(x) for x in args.layers.split(","))
    if not set(layers) <= set(ik.FAULT_LAYERS):
        parser.error(f"layers must be among {ik.FAULT_LAYERS}")
    out_path = Path(args.out) if args.out else H.results_base() / "diag" / "decode_diag.json"
    started = time.monotonic()

    H.require_kernels()
    device = H.require_gpu()
    setup = H.load_setup()
    inputs = H.checkpoint_inputs(setup)
    snapshot = setup["snapshot"]
    report = {"layers": list(layers), "variants": {n: d for n, (d, _) in D.MATH_VARIANTS.items()},
              "layouts": {n: spec[1] for n, spec in D.LAYOUTS.items()}, "current": {"math": D.CURRENT_MATH, "layouts": D.CURRENT_LAYOUT}}

    # b (static part): the statements on the loading path, in the installed transformers
    report["source_locations"] = D.source_locations()
    report["transformers_source_sha256"] = D.source_file_hashes()

    # a + b: load exactly as 01 does, with the loader traced
    H.reset_peak_memory(device)
    with D.LoaderTrace(capture_layers=layers) as trace:
        model, load_seconds = H.load_model(snapshot, device)
    report["load_seconds"] = load_seconds
    quant = getattr(model.config, "quantization_config", None)
    report["quantization"] = {"config_quantization_config": quant if isinstance(quant, (dict, type(None))) else str(quant),
                              "model_hf_quantizer": type(getattr(model, "hf_quantizer", None)).__name__,
                              "model_class": type(model).__name__, "config_model_type": getattr(model.config, "model_type", None)}
    report["trace"] = trace_report(trace, layers)
    set_sha = {(s["layer"], s["target_name"]): s.get("sha256") for s in trace.set_params}
    runtime = {}
    for layer in layers:
        info = D.runtime_tensor_info(model, layer)
        params = ik.expert_parameters(model, layer)
        for which, param in params.items():
            name = next(n for n, p in model.named_parameters() if p is param)
            sha = D.tensor_sha256(param)
            loader_sha = next((v for (lyr, target), v in set_sha.items() if lyr == layer and target.endswith(name.split("mlp.experts.")[1])
                               and f"layers.{layer}." in target), None)
            info[name].update({"which": which, "sha256": sha, "loader_set_sha256": loader_sha,
                               "unchanged_since_loader_set": None if loader_sha is None else sha == loader_sha,
                               "abs_max": float(param.detach().float().abs().max()),
                               "finite": bool(torch.isfinite(param.detach()).all())})
        runtime[f"layer{layer:02d}"] = info
    report["runtime_tensors"] = runtime

    # reference logits of the model as from_pretrained left it (01's reference)
    tokenizer = H.load_tokenizer(snapshot)
    sets = H.load_sets()
    sentences = sets["datasets"]["sst2-validation-872"][0][:H.LOAD_CHECK_PROMPTS_PER_FORMAT]
    prompts = H.encode(sentences, tokenizer, "raw", sets["demonstrations"]) + H.encode(sentences, tokenizer, "chat", sets["demonstrations"])
    reference = H.last_logits(model, prompts, device) if not args.skip_logits else None

    # c: every variant x layout against the runtime tensors
    comparisons = {}
    with ExitStack() as stack:
        source = H.code_source(snapshot, stack)
        for layer in layers:
            params = ik.expert_parameters(model, layer)
            for which in ik.TENSORS:
                extra = {}
                received = trace.received.get((layer, which))
                if received is not None:
                    decoded = D._transformers_op(*(received[k].to(device) for k in ("packed", "scale", "amax", "denominator")),
                                                 params[which].dtype)
                    extra[D.RECEIVED_VARIANT] = (D.RECEIVED_DESCRIPTION, decoded)
                key = f"layer{layer:02d}.{which}"
                comparisons[key] = D.compare_all(checkpoint_inputs(source, layer, which, device), params[which].detach(), which, extra=extra)
                extra.clear()
                best = D.closest(comparisons[key])
                current = comparisons[key][f"{D.CURRENT_MATH}|{D.CURRENT_LAYOUT[which]}"]
                print(f"{key}: current {'bit-identical' if current['bit_identical'] else 'DIFFERS'} "
                      f"({current.get('fraction_differing', float('nan')):.4%} differ, max {current.get('max_ulp_diff')} ulp); "
                      f"closest {best} ({comparisons[key][best].get('fraction_differing', float('nan')):.4%} differ, "
                      f"max {comparisons[key][best].get('max_ulp_diff')} ulp)", flush=True)
        report["comparisons"] = comparisons
        report["closest_per_tensor"] = {k: D.closest(v) for k, v in comparisons.items()}
        report["bit_identical_per_tensor"] = {k: sorted(n for n, r in v.items() if r["bit_identical"]) for k, v in comparisons.items()}
        eligible = list(D.MATH_VARIANTS)          # computable for all 20 layers from the checkpoint alone
        math, layouts, table = D.choose_global(comparisons, eligible)
        report["closest_global"] = {"math": math, "layouts": layouts, "rule": "most tensors bit-identical, then fewest differing "
                                    "elements, then smallest max ULP; one math variant for all tensors, best layout per kind; "
                                    f"only variants computable from the checkpoint ({D.RECEIVED_VARIANT} is evidence only)",
                                    "table": table}

        # d: logits with the current decode and with the closest variant, all 20 NVFP4 layers rewritten
        if not args.skip_logits:
            report["logits"] = {}
            runs = [("current", D.CURRENT_MATH, dict(D.CURRENT_LAYOUT))]
            if (math, layouts) != (D.CURRENT_MATH, D.CURRENT_LAYOUT):
                runs.append(("closest", math, layouts))
            for label, m, lay in runs:
                write_variant(model, source, m, lay, device, ik.FAULT_LAYERS)
                comparison = H.compare_logits(reference, H.last_logits(model, prompts, device))
                report["logits"][label] = {"math": m, "layouts": lay, **comparison}
                print(f"logits, {label} ({m} {lay}): max |diff| {comparison['max_abs_diff']:.6g} (bf16 bound {comparison['bound']:.4g}); "
                      f"argmax {comparison['argmax_matches']}/{comparison['prompts']}", flush=True)

    report["peak_memory"] = H.peak_memory(device)
    report["seconds"] = time.monotonic() - started
    report["run_record"] = H.run_record("decode_diag", inputs=dict(inputs, sets_sha256=sets["hashes"]))
    H.write_json(out_path, report)
    print_summary(report, out_path)


def print_summary(report, out_path):
    print("\n== SUMMARY")
    q = report["quantization"]
    print(f"model {q['model_class']} ({q['config_model_type']}); hf_quantizer {q['model_hf_quantizer']}")
    s = report["trace"]["summary"]
    print(f"loader: {s['dequantize_calls']} Inkling2LoopDequantizeExperts calls (layers {s['dequantize_layers']}), "
          f"{s['interleave_calls']} Interleave calls; expert checkpoint tensors cast (stored -> materialized): {s['cast_plan']}")
    lr = s["loading_report"]
    print(f"loading report: missing expert keys {len(lr.get('missing_expert_keys', []))}, unexpected {len(lr.get('unexpected_expert_keys', []))}, "
          f"mismatched {len(lr.get('mismatched_expert_keys', []))}, conversion errors {len(lr.get('conversion_errors', {}))}")
    for key, dtypes in report["trace"]["received_input_dtypes"].items():
        print(f"op received {key}: {dtypes}")
    shadow = next((c for c in report["trace"]["op_calls_traced_layers"] if "shadow_steps" in c), None)
    if shadow:
        print(f"op statements on {shadow['full_layer_name']} (re-run bit-identical to the op: "
              f"{shadow['shadow_first_chunk_bit_identical_to_op']}; torch default dtype {shadow['torch_default_dtype']}):")
        for step in shadow["shadow_steps"]:
            print(f"    {step['statement']} -> {step['result_dtype']}")
    for loc in report["source_locations"]:
        print(f"  {Path(loc['file']).name}:{loc['line']} [{loc['function']}] {loc['code']}   # {loc['label']}")
    for layer, info in report["runtime_tensors"].items():
        for name, t in info.items():
            if t["kind"] == "parameter":
                print(f"runtime {name}: {t['shape']} {t['dtype']} on {t['device']} ({t['state']}); "
                      f"equal to what the loader set: {t.get('unchanged_since_loader_set')}")
    print("bit-identical variants per tensor:")
    for key, names in report["bit_identical_per_tensor"].items():
        print(f"  {key}: {names if names else 'none'}")
    g = report["closest_global"]
    row = g["table"][g["math"]]
    print(f"closest overall: {g['math']} {g['layouts']} ({row['tensors_bit_identical']}/{len(report['comparisons'])} tensors bit-identical, "
          f"{row['differing_elements']:,} differing elements, max {row['max_ulp_diff']} ulp)")
    for label, value in report.get("logits", {}).items():
        print(f"logits {label}: max |diff| {value['max_abs_diff']:.6g} (bound {value['bound']:.4g}), argmax "
              f"{value['argmax_matches']}/{value['prompts']}")
    print(f"peak GPU allocated {H.gigabytes(report['peak_memory']['max_allocated_bytes'])}; {report['seconds']:.0f} s")
    print(f"wrote {out_path}")
    print("DIAG DONE")


if __name__ == "__main__":
    main()
