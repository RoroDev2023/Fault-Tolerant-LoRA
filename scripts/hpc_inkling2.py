"""Step 15c: Inkling 2 Mini HPC stages. Called by hpc/*.sh / *.sbatch (which set RESULTS_DIR, HF_HOME, PYTHONPATH).

  setup        download the checkpoint (no mtp.safetensors) and the pinned SST-2 files; hash; build the sets
  prefetch-kernels  download the pinned hub kernels (GPU node with internet), point their version refs at them,
               check an offline import loads exactly those revisions -> setup/kernels.json
  load-check   transformers' load vs our code path (packed codes on CPU -> write_expert_weights) on 20 prompts

load-check, pattern-task, eval-task and fault-task take --decode (default sources_cast_to_param_dtype, bit-identical to
transformers' from_pretrained; fp32_scales = the old decode, only when asked for). Every run record names it.
  clean        prompt-format choice on prompt-selection-500, clean test accuracy, margins, 80% gate
  benchmark    N LoRA training steps (option A or B), seconds per step and peak memory
  pattern-task one 03a array task (CPU only): pattern, 9-check audit, per-layer checksums -> patterns/<task>/
  eval-task    one 03b array task (GPU): verify the 03a record, regenerate + checksum, faulty bf16 weights, both test sets
  fault-task   DEPRECATED single-job 03 array task: pattern, audit, faulty bf16 weights, both test sets
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fault_lora.evaluation import inkling2_hpc as H  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_patterns as P  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_tasks as T  # noqa: E402


def _dir_bytes(path):
    path = Path(path)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink()) if path.exists() else 0


def cmd_setup(args):
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    hub = Path(os.environ["HF_HOME"]) / "hub"
    model_cache = hub / f"models--{H.REPO_ID.replace('/', '--')}"
    before = _dir_bytes(model_cache)
    snapshot = Path(snapshot_download(H.REPO_ID, revision=H.REVISION, ignore_patterns=list(H.SKIPPED_FILES)))
    model_bytes = _dir_bytes(model_cache) - before
    remote = {s.rfilename: s for s in api.model_info(H.REPO_ID, revision=H.REVISION, files_metadata=True).siblings}
    files = {}
    for name, info in sorted(remote.items()):
        if name in H.SKIPPED_FILES:
            continue
        path = snapshot / name
        if not path.exists():
            raise FileNotFoundError(f"{path} was not downloaded")
        digest = H.sha256_file(path)
        if path.stat().st_size != info.size:
            raise ValueError(f"{name}: {path.stat().st_size} bytes, the Hub says {info.size}")
        if info.lfs is not None and digest != info.lfs.sha256:
            raise ValueError(f"{name}: SHA-256 differs from the Hub's LFS SHA-256")
        files[name] = {"bytes": info.size, "sha256": digest, "hub_lfs_sha256": info.lfs.sha256 if info.lfs else None}
        print(f"  {name}: {info.size:,} bytes, sha256 {digest[:16]}... {'(= Hub LFS)' if info.lfs else ''}")
    root = H.data_root()
    data_cache = root / "data" / "hf-cache" / "hub"
    data_before = _dir_bytes(data_cache)
    for repo, (revision, paths) in H.DATASETS.items():
        snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=paths, cache_dir=str(data_cache))
    data_bytes = _dir_bytes(data_cache) - data_before
    sets = H.load_sets()            # checks every file hash and every recorded set hash
    counts = {name: len(value[1]) for name, value in sets["datasets"].items()}
    setup = {"snapshot": str(snapshot), "repo": H.REPO_ID, "revision": H.REVISION, "skipped": list(H.SKIPPED_FILES),
             "model_files": files, "model_bytes_downloaded_now": model_bytes, "dataset_bytes_downloaded_now": data_bytes,
             "data_root": str(root), "set_sizes": counts, "set_sha256": sets["hashes"], "lora_train_size": len(sets["lora_train"][1]),
             "run_record": H.run_record("setup")}
    H.write_json(H.results_base() / "setup" / "setup.json", setup)
    print(f"Model bytes downloaded in this run: {model_bytes:,} (snapshot total {sum(f['bytes'] for f in files.values()):,})")
    print(f"Dataset bytes downloaded in this run: {data_bytes:,}")
    print("Sets:", json.dumps(counts))


def cmd_prefetch_kernels(args):
    from fault_lora.evaluation import inkling2_kernels as K

    record, log = K.prefetch()
    H.write_json(H.results_base() / "setup" / "kernels.json", {"record": record, "prefetch": log,
                                                                 "run_record": H.run_record("prefetch_kernels")})
    for repo, entry in record["kernels"].items():
        print(f"  {repo} @ {entry['revision']} build {entry['build']} (kernels selects {entry['selected_build']}): "
              f"{entry['files']} files, sha256 {entry['files_sha256'][:16]}..., refs {entry['refs']}")
    for repo, loaded in log["offline_imports"].items():
        print(f"  offline import {repo} v{loaded['version']}: loaded {loaded['loaded']}, all pinned")
    print(f"kernels package {record['kernels_package']['installed']} (pinned {record['kernels_package']['pinned']})")
    print("KERNELS OK")


def _common(rehash=False):
    H.require_kernels()            # fail before any work if a hub kernel is missing or at another revision
    setup = H.load_setup()
    inputs = H.checkpoint_inputs(setup, rehash=rehash)
    inputs["setup_json_sha256"] = H.sha256_file(H.results_base() / "setup" / "setup.json")
    return setup, inputs


def _label_ids(tokenizer):
    from fault_lora.evaluation.inkling2_sst2 import label_token_ids

    ids, info = label_token_ids(tokenizer)
    return ids, info


def cmd_load_check(args):
    import torch

    from fault_lora.memory import inkling2_faults as ik
    from fault_lora.memory import nvfp4_codes as nv

    device = H.require_gpu()
    setup, inputs = _common(rehash=True)
    snapshot = setup["snapshot"]
    tokenizer = H.load_tokenizer(snapshot)
    sets = H.load_sets()
    inputs["sets_sha256"] = sets["hashes"]
    sentences = sets["datasets"]["sst2-validation-872"][0][:H.LOAD_CHECK_PROMPTS_PER_FORMAT]
    prompts = H.encode(sentences, tokenizer, "raw", sets["demonstrations"]) + H.encode(sentences, tokenizer, "chat", sets["demonstrations"])
    H.reset_peak_memory(device)
    model, load_seconds = H.load_model(snapshot, device)
    reference = H.last_logits(model, prompts, device)
    tensors = {}
    with ExitStack() as stack:
        source = H.code_source(snapshot, stack)
        for layer in ik.FAULT_LAYERS:
            params = ik.expert_parameters(model, layer)
            for which in ik.TENSORS:
                scale, amax, denominator = source.scales(layer, which)
                theirs = params[which].detach().cpu()
                ours = nv.decode_packed(source.packed(layer, which), scale, amax, denominator, theirs.dtype, decode=args.decode)
                ours = nv.deinterleave_gate_up(ours) if which == "w13" else ours
                tensors[f"layer{layer:02d}.{which}"] = {"dtype": str(theirs.dtype), "bit_identical": H.bit_equal(ours, theirs),
                                                        "max_abs_diff": float((ours.float() - theirs.float()).abs().max())}
                params[which].detach().zero_()          # our path must supply every expert weight of layers 0-19
        ik.write_expert_weights(model, source, ik.FAULT_LAYERS, decode=args.decode)
    candidate = H.last_logits(model, prompts, device)
    comparison = H.compare_logits(reference, candidate)
    identical = all(t["bit_identical"] for t in tensors.values())
    passed = identical and comparison["within_bound"] and comparison["argmax_all_match"]
    result = {"passed": passed, "prompts": {"count": len(prompts), "formats": ["raw"] * len(sentences) + ["chat"] * len(sentences),
                                            "source": f"first {len(sentences)} of sst2-validation-872", "token_lengths": [len(p) for p in prompts]},
              "logits": comparison, "expert_tensors_bit_identical": identical, "expert_tensors": tensors,
              "load_seconds": load_seconds, "peak_memory": H.peak_memory(device),
              "expert_decode": nv.decode_record(args.decode),
              "run_record": H.run_record("load_check", inputs=inputs, decode=args.decode)}
    H.write_json(H.results_base() / "load_check" / "load_check.json", result)
    print(f"Decode variant: {args.decode}")
    print(f"Logits over {len(prompts)} prompts: max |diff| {comparison['max_abs_diff']:.6g} (bf16 bound {comparison['bound']:.4g}); "
          f"argmax matches {comparison['argmax_matches']}/{comparison['prompts']}; expert tensors bit-identical: {identical}")
    print(f"Peak GPU memory allocated: {H.gigabytes(result['peak_memory']['max_allocated_bytes'])} "
          f"(reserved {H.gigabytes(result['peak_memory']['max_reserved_bytes'])}); load {load_seconds:.0f} s")
    if not passed:
        bad = [k for k, v in tensors.items() if not v["bit_identical"]]
        sys.exit(f"LOAD CHECK FAILED: transformers' load and our code path disagree beyond bf16 rounding "
                 f"(non-identical tensors: {bad[:5]}{'...' if len(bad) > 5 else ''}). Do not run later stages.")
    print("LOAD CHECK PASSED")


def cmd_clean(args):
    import torch

    device = H.require_gpu()
    base = H.results_base()
    check = base / "load_check" / "load_check.json"
    if not check.exists() or not json.loads(check.read_text())["passed"]:
        sys.exit(f"{check} missing or failed: run hpc/01_load_check.sbatch first")
    setup, inputs = _common()
    snapshot = setup["snapshot"]
    tokenizer = H.load_tokenizer(snapshot)
    label_ids, label_info = _label_ids(tokenizer)
    sets = H.load_sets()
    inputs["sets_sha256"] = sets["hashes"]
    H.reset_peak_memory(device)
    model, load_seconds = H.load_model(snapshot, device)
    out = base / "clean"
    selection_name = "prompt-selection-500"
    candidates = {}
    for prompt_format in ("raw", "chat"):
        result = H.evaluate(model, tokenizer, sets, [selection_name], prompt_format, label_ids, tokenizer.pad_token_id, device)
        candidates[prompt_format] = H.save_margins(out / f"selection_{prompt_format}", result)[selection_name]
        print(f"{prompt_format}: prompt-selection-500 accuracy {candidates[prompt_format]['accuracy']:.4f}, "
              f"mean prompt tokens {candidates[prompt_format]['prompt_tokens_mean']:.1f}")
    choice = max(candidates, key=lambda f: (candidates[f]["accuracy"], -candidates[f]["prompt_tokens_mean"]))
    rule = "higher accuracy on prompt-selection-500; tie -> shorter mean prompt (tokens)"
    H.write_json(out / "prompt_choice.json", {"prompt_format": choice, "rule": rule, "candidates": candidates,
                                              "label_tokens": label_info, "label_ids": label_ids, "pad_id": tokenizer.pad_token_id,
                                              "demonstration_rows": sets["demonstration_rows"]})
    tests = H.evaluate(model, tokenizer, sets, list(T.TEST_SETS), choice, label_ids, tokenizer.pad_token_id, device)
    accuracy_view = H.save_margins(out, tests)
    gate_acc = accuracy_view[H.GATE_SET]["accuracy"]
    gate = {"passed": gate_acc >= H.GATE_ACCURACY, "accuracy": gate_acc, "threshold": H.GATE_ACCURACY, "set": H.GATE_SET}
    H.write_json(out / "gate.json", gate)
    H.write_json(out / "clean_eval.json", {"prompt_format": choice, "accuracy": {n: v["accuracy"] for n, v in accuracy_view.items()},
                                           "details": accuracy_view, "load_seconds": load_seconds, "peak_memory": H.peak_memory(device),
                                           "run_record": H.run_record("clean", inputs=inputs)})
    print(f"Chosen format: {choice}")
    for name, value in accuracy_view.items():
        print(f"{name}: accuracy {value['accuracy']:.4f} ({value['num_correct']}/{value['num_examples']}), {value['seconds']:.1f} s")
    if not gate["passed"]:
        print(f"WARNING: clean {H.GATE_SET} accuracy {gate_acc:.4f} is below {H.GATE_ACCURACY}. Later stages (benchmark, "
              "faults) are stopped. Inspect the clean results before spending more GPU hours.")


def cmd_benchmark(args):
    import torch

    from fault_lora.models import inkling2_lora as L

    device = H.require_gpu()
    H.require_gate()
    choice = H.chosen_format()
    setup, inputs = _common()
    snapshot = setup["snapshot"]
    tokenizer = H.load_tokenizer(snapshot)
    sets = H.load_sets()
    count = args.steps * args.batch_size
    train_sentences, train_labels = (v[:count] for v in sets["lora_train"])
    selection_sentences, selection_labels = (v[:16] for v in sets["datasets"]["selection"])
    train_ids = H.encode(train_sentences, tokenizer, choice["prompt_format"], sets["demonstrations"])
    selection_ids = H.encode(selection_sentences, tokenizer, choice["prompt_format"], sets["demonstrations"])
    model, load_seconds = H.load_model(snapshot, device)
    torch.manual_seed(args.seed)
    model = L.add_lora(model, args.option)
    counts = L.adapter_parameter_count(model)
    H.reset_peak_memory(device)
    stamps, losses = [time.monotonic()], []

    def on_step(step, loss, norm):
        H.synchronize(device)
        stamps.append(time.monotonic())
        losses.append(loss)
        print(f"step {step}: loss {loss:.4f}, grad norm {norm:.4f}, {stamps[-1] - stamps[-2]:.2f} s", flush=True)

    config = L.TrainConfig(batch_size=args.batch_size, max_steps=args.steps, evaluations_per_epoch=1, gradient_checkpointing=True,
                           seed=args.seed)
    L.train_adapter(model, (train_ids, list(train_labels)), (selection_ids, list(selection_labels)), choice["label_ids"],
                    choice["pad_id"], config, device, on_step)
    intervals = [b - a for a, b in zip(stamps, stamps[1:])]
    steady = intervals[1:]
    result = {"option": args.option, "steps": args.steps, "batch_size": args.batch_size, "gradient_checkpointing": True,
              "prompt_format": choice["prompt_format"], "adapter_parameters": counts,
              "prompt_tokens_mean": sum(map(len, train_ids)) / len(train_ids), "prompt_tokens_max": max(map(len, train_ids)),
              "first_interval_seconds": intervals[0],
              "first_interval_note": "includes the 16-example selection evaluation at step 0 and warm-up",
              "seconds_per_step_mean": statistics.fmean(steady), "seconds_per_step_median": statistics.median(steady),
              "seconds_per_step_steps": f"2-{args.steps}", "step_seconds": intervals, "losses": losses,
              "peak_memory_training": H.peak_memory(device), "load_seconds": load_seconds,
              "run_record": H.run_record("benchmark", seeds={"torch": args.seed, "data_order": args.seed}, inputs=inputs)}
    H.write_json(H.results_base() / "clean" / f"benchmark_{args.option}.json", result)
    print(f"Option {args.option}: {result['seconds_per_step_mean']:.2f} s/step (mean of steps 2-{args.steps}), "
          f"peak allocated {H.gigabytes(result['peak_memory_training']['max_allocated_bytes'])}, "
          f"reserved {H.gigabytes(result['peak_memory_training']['max_reserved_bytes'])}")


def nv_record(args):
    from fault_lora.memory import nvfp4_codes as nv

    return nv.decode_record(args.decode)


def array_task(args):
    """The grid task of this array index (--index, else $SLURM_ARRAY_TASK_ID); the same mapping for 03, 03a and 03b."""
    index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    return T.task(index)


def cmd_pattern_task(args):
    from fault_lora.evaluation.inkling2_fault_audit import audit_pattern
    from fault_lora.memory import inkling2_faults as ik

    t = array_task(args)
    out = P.pattern_dir(H.results_base(), t)
    if (out / P.RECORD_FILE).exists():
        print(f"{out / P.RECORD_FILE} exists; pattern task {t['index']} already done")
        return
    setup, inputs = _common()
    print(f"Pattern task {t['index']}: {T.task_name(t)} (CPU only)", flush=True)
    spec = P.task_fault_spec(t)
    timings = {}
    with ExitStack() as stack:
        source = H.code_source(setup["snapshot"], stack)
        started = time.monotonic()
        pattern = ik.generate_pattern(source, spec, seed=t["seed"], region=t["region"])
        timings["pattern_seconds"] = time.monotonic() - started
        print(f"pattern: {pattern['totals']['faults']:,} faults in {timings['pattern_seconds']:.0f} s", flush=True)
        started = time.monotonic()
        checks = audit_pattern(source, pattern, decode=args.decode)
        timings["audit_seconds"] = time.monotonic() - started
        print(f"audit: all {len(checks)} checks passed in {timings['audit_seconds']:.0f} s", flush=True)
    started = time.monotonic()
    H.write_json(out / P.PATTERN_FILE, pattern)
    H.write_json(out / P.AUDIT_FILE, checks)
    checksums = P.layer_checksums(pattern)
    digest = H.pattern_digest(pattern)
    pattern_sha = H.sha256_file(out / P.PATTERN_FILE)
    timings["checksum_and_write_seconds"] = time.monotonic() - started
    record = {"task": t, "task_name": T.task_name(t), "spec": spec, "layers": pattern["layers"],
              "layer_checksums": checksums, "layer_checksum_rule": P.__doc__.split("Per-layer checksum")[1].strip(),
              "pattern_digest": digest, "pattern_json_sha256": pattern_sha, "audit_json_sha256": H.sha256_file(out / P.AUDIT_FILE),
              "audit_passed": all(c["passed"] for c in checks.values()), "audit_checks": {k: c["passed"] for k, c in checks.items()},
              "pattern_totals": pattern["totals"], "timings": timings, "expert_decode": nv_record(args),
              "run_record": H.run_record("pattern_task", decode=args.decode, seeds={"pattern_seed": t["seed"], "derived_seed_rule": ik.SEED_RULE},
                                         inputs=inputs, extra={"pattern_checksums": {"digest": digest, "records": len(pattern["record_order"]),
                                                                                     "layers": len(checksums)}})}
    H.write_json(out / P.RECORD_FILE, record)          # last: its presence marks the task as done
    print(f"record: {len(checksums)} layer checksums, digest {digest[:16]}... -> {out / P.RECORD_FILE}")


def cmd_eval_task(args):
    from fault_lora.memory import inkling2_faults as ik

    t = array_task(args)
    base = H.results_base()
    out = base / "faults" / T.task_name(t)
    if (out / T.RESULT_FILE).exists():
        print(f"{out / T.RESULT_FILE} exists; task {t['index']} already done")
        return
    setup, inputs = _common()
    # Refuse before touching the GPU: no 03a record, or one that disagrees with pattern.json / the task / the checkpoint.
    pattern, record = P.verify_pattern_record(base, t, checkpoint_files_sha256=inputs["files_sha256"])
    pattern_decode = (record.get("expert_decode") or {}).get("variant")
    if pattern_decode is not None and pattern_decode != args.decode:
        sys.exit(f"03a record decoded with {pattern_decode!r} (audit), this 03b run with {args.decode!r}: use the same --decode")
    record_path = P.pattern_dir(base, t) / P.RECORD_FILE
    device = H.require_gpu()
    H.require_gate()
    choice = H.chosen_format()
    snapshot = setup["snapshot"]
    print(f"Eval task {t['index']}: {T.task_name(t)}; 03a record verified ({len(record['layer_checksums'])} layers)", flush=True)
    timings = {}
    with ExitStack() as stack:
        source = H.code_source(snapshot, stack)
        tokenizer = H.load_tokenizer(snapshot)
        sets = H.load_sets()
        inputs["sets_sha256"] = sets["hashes"]
        H.reset_peak_memory(device)
        model, timings["load_seconds"] = H.load_model(snapshot, device)
        verifier = P.RegeneratedLayerChecksums(pattern, record["layer_checksums"])
        change, timings["build_seconds"] = H.build_faulty_weights(model, source, pattern, on_entry=verifier, decode=args.decode)
        verified = verifier.verify()
        print(f"faulty weights built in {timings['build_seconds']:.0f} s; all {len(verified)} regenerated layer checksums "
              "match the 03a record", flush=True)
    started = time.monotonic()
    tests = H.evaluate(model, tokenizer, sets, list(T.TEST_SETS), choice["prompt_format"], choice["label_ids"], choice["pad_id"], device)
    timings["evaluate_seconds"] = time.monotonic() - started
    view = H.save_margins(out, tests)
    digest = H.pattern_digest(pattern)
    record_sha = H.sha256_file(record_path)
    result = {"task": t, "pipeline": "03a+03b", "prompt_format": choice["prompt_format"],
              "accuracy": {n: v["accuracy"] for n, v in view.items()}, "details": view,
              "pattern_totals": pattern["totals"], "pattern_digest": digest, "pattern_json_sha256": record["pattern_json_sha256"],
              "audit_passed": record["audit_passed"], "audit_source": "03a record (not re-run in 03b)",
              "pattern_record": {"path": str(record_path), "record_json_sha256": record_sha, "layers_verified": len(verified),
                                 "layer_checksums": verified, "audit_utc": record["run_record"]["utc"],
                                 "audit_slurm": record["run_record"].get("slurm", {})},
              "fault_change": change, "expert_decode": nv_record(args), "pattern_record_expert_decode": pattern_decode,
              "fault_change_units": "decoded float32 weight units (code value x block scale x amax / denominator, scales as the "
                                    "decode variant uses them), before the bf16 cast",
              "timings": timings, "peak_memory": H.peak_memory(device),
              "run_record": H.run_record("eval_task", decode=args.decode, seeds={"pattern_seed": t["seed"], "derived_seed_rule": ik.SEED_RULE},
                                         inputs=dict(inputs, prompt_choice_sha256=H.sha256_file(base / "clean" / "prompt_choice.json"),
                                                     pattern_record_sha256=record_sha),
                                         extra={"pattern_checksums": {"digest": digest, "records": len(pattern["record_order"]),
                                                                      "layers_verified": len(verified)}})}
    H.write_json(out / T.RESULT_FILE, result)
    for name, value in view.items():
        print(f"{name}: accuracy {value['accuracy']:.4f} ({value['seconds']:.0f} s)")


def cmd_fault_task(args):
    """DEPRECATED (hpc/03_faults.sbatch): pattern, audit, build and evaluation in one GPU job. Use pattern-task + eval-task."""
    import torch

    from fault_lora.evaluation.inkling2_fault_audit import audit_pattern
    from fault_lora.memory import inkling2_faults as ik

    t = array_task(args)
    index = t["index"]
    out = H.results_base() / "faults" / T.task_name(t)
    if (out / T.RESULT_FILE).exists():
        print(f"{out / T.RESULT_FILE} exists; task {index} already done")
        return
    device = H.require_gpu()
    H.require_gate()
    choice = H.chosen_format()
    setup, inputs = _common()
    snapshot = setup["snapshot"]
    print(f"Task {index}: {T.task_name(t)}", flush=True)
    spec = P.task_fault_spec(t)
    timings = {}
    with ExitStack() as stack:
        source = H.code_source(snapshot, stack)
        started = time.monotonic()
        pattern = ik.generate_pattern(source, spec, seed=t["seed"], region=t["region"])
        timings["pattern_seconds"] = time.monotonic() - started
        H.write_json(out / "pattern.json", pattern)
        print(f"pattern: {pattern['totals']['faults']:,} faults in {timings['pattern_seconds']:.0f} s", flush=True)
        started = time.monotonic()
        checks = audit_pattern(source, pattern, decode=args.decode)
        timings["audit_seconds"] = time.monotonic() - started
        H.write_json(out / "audit.json", checks)
        print(f"audit: all {len(checks)} checks passed in {timings['audit_seconds']:.0f} s", flush=True)
        tokenizer = H.load_tokenizer(snapshot)
        sets = H.load_sets()
        inputs["sets_sha256"] = sets["hashes"]
        H.reset_peak_memory(device)
        model, timings["load_seconds"] = H.load_model(snapshot, device)
        change, timings["build_seconds"] = H.build_faulty_weights(model, source, pattern, decode=args.decode)
        print(f"faulty weights built in {timings['build_seconds']:.0f} s", flush=True)
    tests = H.evaluate(model, tokenizer, sets, list(T.TEST_SETS), choice["prompt_format"], choice["label_ids"], choice["pad_id"], device)
    view = H.save_margins(out, tests)
    digest = H.pattern_digest(pattern)
    result = {"task": t, "pipeline": "03 (deprecated single job)", "prompt_format": choice["prompt_format"], "accuracy": {n: v["accuracy"] for n, v in view.items()},
              "details": view, "pattern_totals": pattern["totals"], "pattern_digest": digest,
              "pattern_json_sha256": H.sha256_file(out / "pattern.json"),
              "audit_passed": all(c["passed"] for c in checks.values()), "fault_change": change, "expert_decode": nv_record(args),
              "fault_change_units": "decoded float32 weight units (code value x block scale x amax / denominator, scales as the "
                                    "decode variant uses them), before the bf16 cast",
              "timings": timings, "peak_memory": H.peak_memory(device),
              "run_record": H.run_record("fault_task", decode=args.decode, seeds={"pattern_seed": t["seed"], "derived_seed_rule": ik.SEED_RULE},
                                         inputs=dict(inputs, prompt_choice_sha256=H.sha256_file(H.results_base() / "clean" / "prompt_choice.json")),
                                         extra={"pattern_checksums": {"digest": digest, "records": len(pattern["record_order"])}})}
    H.write_json(out / T.RESULT_FILE, result)
    for name, value in view.items():
        print(f"{name}: accuracy {value['accuracy']:.4f} ({value['seconds']:.0f} s)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    sub.add_parser("prefetch-kernels")
    from fault_lora.memory import nvfp4_codes as nv

    def add_decode(p):
        p.add_argument("--decode", choices=sorted(nv.DECODE_VARIANTS), default=nv.DEFAULT_DECODE,
                       help=f"NVFP4 decode of the expert codes (default {nv.DEFAULT_DECODE}: bit-identical to transformers' "
                            f"from_pretrained; {nv.DECODE_FP32_SCALES}: the old decode, only on request)")
        return p
    add_decode(sub.add_parser("load-check"))
    sub.add_parser("clean")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--option", choices=("A", "B"), required=True)
    bench.add_argument("--steps", type=int, required=True)
    bench.add_argument("--batch-size", type=int, default=8)
    bench.add_argument("--seed", type=int, default=42)
    for name in ("pattern-task", "eval-task", "fault-task"):
        add_decode(sub.add_parser(name)).add_argument("--index", type=int, help="array index (default: $SLURM_ARRAY_TASK_ID)")
    args = parser.parse_args(argv)
    {"setup": cmd_setup, "prefetch-kernels": cmd_prefetch_kernels, "load-check": cmd_load_check, "clean": cmd_clean, "benchmark": cmd_benchmark,
     "pattern-task": cmd_pattern_task, "eval-task": cmd_eval_task, "fault-task": cmd_fault_task}[args.command](args)


if __name__ == "__main__":
    main()
