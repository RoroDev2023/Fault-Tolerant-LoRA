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

Step 15d (every job that builds faulty weights runs the "faults reached the model" check before evaluating:
live expert parameters vs the clean decode, and logits on 5 fixed prompts vs the same model before the build):
  setup-wikitext        login node: download the pinned WikiText-2 raw test parquet -> setup/wikitext.json
  reach-task            03c (GPU): rebuild a finished 03b task's weights, Task 1 check, re-score sst2-validation-872
                        and compare with the 03b margins -> faults/<task>/reach.json
  control-pattern-task  05a (CPU): 03a-style pattern + audit for the adjacent p = 0.5 / 1.0 controls
  control-task          05 (GPU): one positive control, Task 1 check, both SST-2 sets + margins -> controls/<name>/
  ppl-task              06 (GPU): clean, adjacent p = 0.05 / 0.2 (seed 0) and the controls: Task 1 check,
                        WikiText-2 perplexity, hidden-state cosine on 20 prompts -> ppl/<name>/result.json
  weight-stats          03d (CPU): Task 3, per-layer mean |w|, RMS and relative Frobenius error for p = 0.01/0.05/0.2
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
from fault_lora.evaluation import inkling2_reach as R  # noqa: E402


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
    _pattern_task(array_task(args), args)


def _pattern_task(t, args):
    """One 03a-style pattern task (grid task, or an adjacent positive control): pattern, audit, checksums, record."""
    from fault_lora.evaluation.inkling2_fault_audit import audit_pattern
    from fault_lora.memory import inkling2_faults as ik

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
        probe_ids, probe_info = _probe_ids(sets, tokenizer, choice, R.TASK1_PROMPTS)
        clean_probe = R.forward_probe(model, probe_ids, device)
        change, verified, reach = _build_pattern_and_check(model, source, pattern, record, args, timings)
        _probe_and_require(model, probe_ids, probe_info, clean_probe, reach, device, out / "reach_failed.json", timings)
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
              "fault_change": change, "reach": reach, "expert_decode": nv_record(args), "pattern_record_expert_decode": pattern_decode,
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


# ------------------------------------------------------------------ Step 15d

EXPECTED_PATTERN_RULE = ("per regenerated fault: (E2M1[level] * block_scale) * (amax / den) in float32 for the level before "
                         "and after, each cast to bf16; counted when the two bf16 values differ (-0 == +0)")
EXPECTED_TRANSFORM_RULE = "elements whose bf16 decode of the transformed codes differs from the bf16 decode of the clean codes (-0 == +0)"


def _probe_ids(sets, tokenizer, choice, count):
    ids, info = R.probe_prompts(sets, H.encode, tokenizer, choice["prompt_format"], count)
    return ids, dict(info, count=len(ids), token_lengths=[len(s) for s in ids])


def _expert_dtype(model):
    """dtype of the live expert parameters (bf16 on the real model), which the expected counts must be cast to."""
    from fault_lora.memory import inkling2_faults as ik

    return ik.expert_parameters(model, ik.FAULT_LAYERS[0])["w13"].dtype


def _resolve_setting(base, t, inputs, args):
    """Before touching the GPU: (pattern, record) of a pattern setting, verified against its 03a/05a record; else (None, None)."""
    if t.get("kind", "pattern") != "pattern":
        return None, None
    pattern, record = P.verify_pattern_record(base, t, checkpoint_files_sha256=inputs["files_sha256"])
    pattern_decode = (record.get("expert_decode") or {}).get("variant")
    if pattern_decode is not None and pattern_decode != args.decode:
        sys.exit(f"pattern record decoded with {pattern_decode!r} (audit), this run with {args.decode!r}: use the same --decode")
    return pattern, record


def _build_pattern_and_check(model, source, pattern, record, args, timings):
    """Faulty build (03a checksums verified layer by layer) + Task 1 element check. Returns (fault_change, checksums, reach)."""
    verifier = P.RegeneratedLayerChecksums(pattern, record["layer_checksums"])
    expected = R.ExpectedChanges(source, dtype=_expert_dtype(model), decode=args.decode)
    change, timings["build_seconds"] = H.build_faulty_weights(model, source, pattern, on_entry=R.chain(verifier, expected), decode=args.decode)
    verified = verifier.verify()
    print(f"faulty weights built in {timings['build_seconds']:.0f} s; all {len(verified)} regenerated layer checksums "
          "match the pattern record", flush=True)
    faults = {k: v["faults"] for k, v in expected.counts.items()}
    if faults != R.pattern_faults_by_tensor(pattern):
        raise R.ReachCheckError("Faults seen while building differ from the pattern's per-record counts")
    started = time.monotonic()
    reach = R.reach_check(model, source, {k: v["value_changes_after_cast"] for k, v in expected.counts.items()}, faults=faults,
                          decode=args.decode, expected_rule=EXPECTED_PATTERN_RULE)
    timings["reach_check_seconds"] = time.monotonic() - started
    reach["value_changes_before_cast"] = change["all"]["value_changes"]
    reach["zero_sign_flips"] = change["all"]["zero_sign_flips"]
    reach["value_changes_lost_in_cast"] = change["all"]["value_changes"] - reach["expected_value_changes"]
    return change, verified, reach


def _build_transform_and_check(model, source, t, args, timings):
    from fault_lora.evaluation import inkling2_controls as C
    from fault_lora.memory import inkling2_faults as ik

    transformed = C.TransformedSource(source, t["mode"], t["seed"])
    started = time.monotonic()
    record = C.transform_record(source, transformed, ik.FAULT_LAYERS, dtype=_expert_dtype(model), decode=args.decode)
    timings["transform_record_seconds"] = time.monotonic() - started
    started = time.monotonic()
    ik.write_expert_weights(model, transformed, ik.FAULT_LAYERS, decode=args.decode)
    timings["build_seconds"] = time.monotonic() - started
    print(f"{t['mode']}: {record['totals']['changed_codes']:,} of {record['totals']['codes']:,} codes changed, digest "
          f"{record['digest'][:16]}...; weights written in {timings['build_seconds']:.0f} s", flush=True)
    started = time.monotonic()
    reach = R.reach_check(model, source, {k: v["value_changes_after_cast"] for k, v in record["tensors"].items()},
                          faults={k: v["changed_codes"] for k, v in record["tensors"].items()}, decode=args.decode,
                          expected_rule=EXPECTED_TRANSFORM_RULE)
    timings["reach_check_seconds"] = time.monotonic() - started
    return record, reach


def _probe_and_require(model, probe_ids, probe_info, clean_probe, reach, device, fail_path, timings, extra=None):
    """Forward the probe prompts on the built model, compare with the clean probe, apply the Task 1 failure rule.

    On failure, writes fail_path ({"passed": false, ...}) and exits non-zero before any evaluation."""
    started = time.monotonic()
    faulty_probe = R.forward_probe(model, probe_ids, device)
    timings["probe_seconds"] = time.monotonic() - started
    reach["probe"] = dict(R.compare_probe(clean_probe, faulty_probe), prompts_info=probe_info)
    print(f"Task 1: {reach['differing_elements']:,} live expert elements (layers 0-19) differ from the clean decode; expected "
          f"{reach['expected_value_changes']:,} (value-changing after the bf16 cast); per-tensor match: {reach['all_tensors_match']}; "
          f"rel. Frobenius error {reach['overall']['relative_frobenius_error']:.4g}; max |logit diff| over "
          f"{reach['probe']['prompts']} prompts {reach['probe']['max_abs_logit_diff']:.4g}", flush=True)
    if not reach["all_tensors_match"]:
        print(f"WARNING: live vs expected counts differ in {reach['mismatched_tensors'][:6]}", flush=True)
    try:
        R.require_reached(reach, reach["probe"])
    except R.ReachCheckError as error:
        H.write_json(fail_path, dict(reach, passed=False, error=str(error), **(extra or {})))
        sys.exit(f"{error} (details: {fail_path})")
    reach["passed"] = True
    return faulty_probe


def cmd_reach_task(args):
    """03c: Task 1 for a finished 03b task. Rebuilds the same (checksum-verified) faulty weights, checks them against the
    clean decode and the clean logits, then re-scores sst2-validation-872 and compares with the 03b margins."""
    from fault_lora.evaluation import inkling2_damage as D

    t = array_task(args)
    base = H.results_base()
    out = base / "faults" / T.task_name(t)
    if (out / D.REACH_FILE).exists():
        print(f"{out / D.REACH_FILE} exists; reach task {t['index']} already done")
        return
    if not (out / T.RESULT_FILE).exists():
        sys.exit(f"{out / T.RESULT_FILE} missing: 03c checks finished 03b tasks; run 03b index {t['index']} first")
    setup, inputs = _common()
    pattern, record = _resolve_setting(base, t, inputs, args)
    evaluated = json.loads((out / T.RESULT_FILE).read_text())
    if evaluated.get("pattern_digest") != H.pattern_digest(pattern):
        sys.exit(f"{out / T.RESULT_FILE}: pattern digest differs from the 03a pattern")
    device = H.require_gpu()
    H.require_gate()
    choice = H.chosen_format()
    print(f"Reach task {t['index']}: {T.task_name(t)}", flush=True)
    timings = {}
    with ExitStack() as stack:
        source = H.code_source(setup["snapshot"], stack)
        tokenizer = H.load_tokenizer(setup["snapshot"])
        sets = H.load_sets()
        inputs["sets_sha256"] = sets["hashes"]
        H.reset_peak_memory(device)
        model, timings["load_seconds"] = H.load_model(setup["snapshot"], device)
        probe_ids, probe_info = _probe_ids(sets, tokenizer, choice, R.TASK1_PROMPTS)
        clean_probe = R.forward_probe(model, probe_ids, device)
        change, verified, reach = _build_pattern_and_check(model, source, pattern, record, args, timings)
        _probe_and_require(model, probe_ids, probe_info, clean_probe, reach, device, out / D.REACH_FILE, timings, {"task": t})
    name = T.TEST_SETS[0]
    started = time.monotonic()
    now = H.evaluate(model, tokenizer, sets, [name], choice["prompt_format"], choice["label_ids"], choice["pad_id"], device)[name]
    timings["rescore_seconds"] = time.monotonic() - started
    then = D.read_margins(out, name)
    rescore = {"set": name, "accuracy_now": now["accuracy"], "accuracy_03b": evaluated["accuracy"][name]}
    if then is not None:
        rescore.update({"predictions_identical": sum(a == b for a, b in zip(now["predictions"], then["predictions"])),
                        "examples": len(now["predictions"]),
                        "max_abs_margin_diff_vs_03b": max(abs(a - b) for a, b in zip(now["margins"], then["margins"]))})
    reach.update({"task": t, "rescore_vs_03b": rescore, "fault_change": change, "pattern_digest": H.pattern_digest(pattern),
                  "layers_verified": len(verified), "timings": timings, "peak_memory": H.peak_memory(device),
                  "run_record": H.run_record("reach_task", decode=args.decode, seeds={"pattern_seed": t["seed"]},
                                             inputs=dict(inputs, prompt_choice_sha256=H.sha256_file(base / "clean" / "prompt_choice.json"),
                                                         result_json_sha256=H.sha256_file(out / T.RESULT_FILE)))})
    H.write_json(out / D.REACH_FILE, reach)
    print(f"re-scored {name}: {now['accuracy']:.4f} now vs {rescore['accuracy_03b']:.4f} in 03b; identical predictions "
          f"{rescore.get('predictions_identical')}/{rescore.get('examples')}")


def cmd_control_pattern_task(args):
    from fault_lora.evaluation import inkling2_controls as C

    t = C.control_task(args.index)
    if t["kind"] != "pattern":
        sys.exit(f"control index {args.index} is a deterministic transform ({t['mode']}); 05a takes {C.pattern_control_indices()}")
    _pattern_task(t, args)


def cmd_control_task(args):
    """05: one positive control (adjacent p = 0.5 / 1.0 pattern, random codes, zero codes), Task 1 check, both SST-2 sets."""
    from fault_lora.evaluation import inkling2_controls as C
    from fault_lora.evaluation import inkling2_damage as D
    from fault_lora.memory import inkling2_faults as ik

    t = C.control_task(args.index)
    base = H.results_base()
    out = base / C.CONTROLS_DIR / C.control_name(t)
    if (out / T.RESULT_FILE).exists():
        print(f"{out / T.RESULT_FILE} exists; control {t['index']} already done")
        return
    setup, inputs = _common()
    pattern, record = _resolve_setting(base, t, inputs, args)
    device = H.require_gpu()
    H.require_gate()
    choice = H.chosen_format()
    print(f"Control {t['index']}: {C.control_name(t)}", flush=True)
    timings, extra = {}, {}
    with ExitStack() as stack:
        source = H.code_source(setup["snapshot"], stack)
        tokenizer = H.load_tokenizer(setup["snapshot"])
        sets = H.load_sets()
        inputs["sets_sha256"] = sets["hashes"]
        H.reset_peak_memory(device)
        model, timings["load_seconds"] = H.load_model(setup["snapshot"], device)
        probe_ids, probe_info = _probe_ids(sets, tokenizer, choice, R.TASK1_PROMPTS)
        clean_probe = R.forward_probe(model, probe_ids, device)
        if pattern is not None:
            change, verified, reach = _build_pattern_and_check(model, source, pattern, record, args, timings)
            extra = {"pattern_totals": pattern["totals"], "pattern_digest": H.pattern_digest(pattern), "fault_change": change,
                     "pattern_record": {"path": str(P.pattern_dir(base, t) / P.RECORD_FILE), "layers_verified": len(verified),
                                        "record_json_sha256": H.sha256_file(P.pattern_dir(base, t) / P.RECORD_FILE)}}
        else:
            transform, reach = _build_transform_and_check(model, source, t, args, timings)
            H.write_json(out / "transform.json", transform)
            extra = {"transform": {k: v for k, v in transform.items() if k != "tensors"},
                     "transform_json_sha256": H.sha256_file(out / "transform.json")}
        _probe_and_require(model, probe_ids, probe_info, clean_probe, reach, device, out / "reach_failed.json", timings, {"task": t})
    started = time.monotonic()
    tests = H.evaluate(model, tokenizer, sets, list(T.TEST_SETS), choice["prompt_format"], choice["label_ids"], choice["pad_id"], device)
    timings["evaluate_seconds"] = time.monotonic() - started
    view = H.save_margins(out, tests)
    result = {"task": t, "name": C.control_name(t), "prompt_format": choice["prompt_format"],
              "accuracy": {n: v["accuracy"] for n, v in view.items()}, "details": view, "margins_vs_clean": D.margin_report(base, out),
              "reach": reach, **extra, "expert_decode": nv_record(args), "fault_layers": list(ik.FAULT_LAYERS),
              "timings": timings, "peak_memory": H.peak_memory(device),
              "run_record": H.run_record("control_task", decode=args.decode, seeds={"control_seed": t["seed"]},
                                         inputs=dict(inputs, prompt_choice_sha256=H.sha256_file(base / "clean" / "prompt_choice.json")))}
    H.write_json(out / T.RESULT_FILE, result)
    for name, value in view.items():
        print(f"{name}: accuracy {value['accuracy']:.4f} ({value['seconds']:.0f} s)")


def cmd_setup_wikitext(args):
    """Login node (internet): download the pinned WikiText-2 raw test parquet, check its SHA-256, count tokens."""
    from fault_lora.evaluation import inkling2_controls as C

    setup = H.load_setup()
    path = C.wikitext_path(H.data_root())
    text, info = C.wikitext_text(path)
    tokenizer = H.load_tokenizer(setup["snapshot"])
    _, windows = C.ppl_token_windows(tokenizer.encode(text, add_special_tokens=False))
    H.write_json(H.results_base() / "setup" / "wikitext.json", {"path": str(path), **info, "windows": windows,
                                                               "tokenizer": "snapshot tokenizer, add_special_tokens=False",
                                                               "run_record": H.run_record("setup_wikitext")})
    print(f"WikiText-2 test: {info['rows']} rows, {windows['tokens_in_text']:,} tokens; using {windows['tokens']:,} "
          f"({windows['windows']} x {windows['context']}); tokens sha256 {windows['tokens_sha256'][:16]}...")


def cmd_ppl_task(args):
    """06: WikiText-2 perplexity and hidden-state cosine (20 prompts) for clean, adjacent p = 0.05 / 0.2 (seed 0) and the controls."""
    from fault_lora.evaluation import inkling2_controls as C

    t = C.ppl_task(args.index)
    base = H.results_base()
    name = C.ppl_name(t)
    out = base / C.PPL_DIR / name
    if (out / T.RESULT_FILE).exists():
        print(f"{out / T.RESULT_FILE} exists; perplexity task {t['index']} already done")
        return
    setup, inputs = _common()
    wiki_setup = base / "setup" / "wikitext.json"
    if not wiki_setup.exists():
        sys.exit(f"{wiki_setup} missing: run `python scripts/hpc_inkling2.py setup-wikitext` on a login node first")
    wiki = json.loads(wiki_setup.read_text())
    pattern, record = _resolve_setting(base, t, inputs, args)
    device = H.require_gpu()
    H.require_gate()
    choice = H.chosen_format()
    print(f"Perplexity task {t['index']}: {name}", flush=True)
    timings, extra = {}, {}
    text, wiki_info = C.wikitext_text(wiki["path"])
    with ExitStack() as stack:
        source = H.code_source(setup["snapshot"], stack)
        tokenizer = H.load_tokenizer(setup["snapshot"])
        windows, window_info = C.ppl_token_windows(tokenizer.encode(text, add_special_tokens=False))
        if window_info["tokens_sha256"] != wiki["windows"]["tokens_sha256"]:
            sys.exit("WikiText-2 token windows differ from setup/wikitext.json (tokenizer or file changed)")
        sets = H.load_sets()
        inputs["sets_sha256"] = sets["hashes"]
        H.reset_peak_memory(device)
        model, timings["load_seconds"] = H.load_model(setup["snapshot"], device)
        probe_ids, probe_info = _probe_ids(sets, tokenizer, choice, R.DRIFT_PROMPTS)
        clean_probe = R.forward_probe(model, probe_ids, device)
        if t["kind"] == "clean":
            started = time.monotonic()
            reach = R.reach_check(model, source, {}, decode=args.decode, expected_rule="clean: no faults, 0 expected")
            timings["reach_check_seconds"] = time.monotonic() - started
        elif pattern is not None:
            change, verified, reach = _build_pattern_and_check(model, source, pattern, record, args, timings)
            extra = {"pattern_totals": pattern["totals"], "pattern_digest": H.pattern_digest(pattern), "fault_change": change}
        else:
            transform, reach = _build_transform_and_check(model, source, t, args, timings)
            extra = {"transform": {k: v for k, v in transform.items() if k != "tensors"}}
        _probe_and_require(model, probe_ids, probe_info, clean_probe, reach, device, out / "reach_failed.json", timings, {"task": t})
    if t["kind"] == "clean":
        reach["probe"]["note"] = "clean vs a second clean pass of the same model: the run-to-run noise floor"
    ppl = C.perplexity(model, windows, device)
    timings["perplexity_seconds"] = ppl["seconds"]
    result = {"task": t, "name": name, "perplexity": ppl, "wikitext": dict(wiki_info, **window_info), "probe": reach["probe"],
              "reach": reach, **extra, "expert_decode": nv_record(args), "timings": timings, "peak_memory": H.peak_memory(device),
              "run_record": H.run_record("ppl_task", decode=args.decode, seeds={"seed": t["seed"]},
                                         inputs=dict(inputs, wikitext_json_sha256=H.sha256_file(wiki_setup)))}
    H.write_json(out / T.RESULT_FILE, result)
    print(f"{name}: WikiText-2 perplexity {ppl['perplexity']:.4f} over {ppl['predicted_tokens']:,} tokens; hidden cosine "
          f"mean {reach['probe']['hidden_cosine_mean']:.6f}, min {reach['probe']['hidden_cosine_min']:.6f}")


def cmd_weight_stats(args):
    """03d (CPU): Task 3 from the clean decode and the 03a patterns of adjacent p = 0.01 / 0.05 / 0.2, seed 0."""
    from fault_lora.evaluation import inkling2_controls as C

    base = H.results_base()
    out = base / C.WEIGHT_STATS_DIR / "weight_stats.json"
    if out.exists():
        print(f"{out} exists; weight statistics already done")
        return
    setup, inputs = _common()
    patterns, records = {}, {}
    for p in C.WEIGHT_STATS_PROBABILITIES:
        index = next(i for i, g in enumerate(T.task_grid()) if g == {"mode": "adjacent", "setting": p, "region": "all", "seed": 0})
        t = T.task(index)
        pattern, record = _resolve_setting(base, t, inputs, args)
        patterns[T.task_name(t)] = pattern
        records[T.task_name(t)] = H.sha256_file(P.pattern_dir(base, t) / P.RECORD_FILE)
    started = time.monotonic()
    with ExitStack() as stack:
        source = H.code_source(setup["snapshot"], stack)
        stats = C.weight_stats(source, patterns, decode=args.decode)
    stats.update({"pattern_record_sha256": records, "seconds": time.monotonic() - started,
                  "run_record": H.run_record("weight_stats", decode=args.decode, inputs=inputs)})
    H.write_json(out, stats)
    clean = stats["clean"]["overall"]
    print(f"clean experts, layers 0-19: mean |w| {clean['mean_abs_w']:.6g}, RMS {clean['rms_w']:.6g}")
    for name, value in stats["patterns"].items():
        o = value["overall"]
        print(f"{name}: rel. Frobenius error {o['relative_frobenius_error']:.4g}; mean |change| per fault {o['mean_abs_change_per_fault']:.4g} "
              f"= {o['mean_abs_change_per_fault_over_mean_abs_w']:.3g} x mean |w|")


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
    for name in ("pattern-task", "eval-task", "fault-task", "reach-task"):
        add_decode(sub.add_parser(name)).add_argument("--index", type=int, help="array index (default: $SLURM_ARRAY_TASK_ID)")
    for name in ("control-pattern-task", "control-task", "ppl-task"):
        add_decode(sub.add_parser(name)).add_argument("--index", type=int, default=_env_index(), help="array index (default: $SLURM_ARRAY_TASK_ID)")
    sub.add_parser("setup-wikitext")
    add_decode(sub.add_parser("weight-stats"))
    args = parser.parse_args(argv)
    if args.command in ("control-pattern-task", "control-task", "ppl-task") and args.index is None:
        parser.error("--index is required outside a Slurm array task")
    {"setup": cmd_setup, "prefetch-kernels": cmd_prefetch_kernels, "load-check": cmd_load_check, "clean": cmd_clean, "benchmark": cmd_benchmark,
     "pattern-task": cmd_pattern_task, "eval-task": cmd_eval_task, "fault-task": cmd_fault_task, "reach-task": cmd_reach_task,
     "control-pattern-task": cmd_control_pattern_task, "control-task": cmd_control_task, "setup-wikitext": cmd_setup_wikitext,
     "ppl-task": cmd_ppl_task, "weight-stats": cmd_weight_stats}[args.command](args)


def _env_index():
    value = os.environ.get("SLURM_ARRAY_TASK_ID")
    return int(value) if value is not None else None


if __name__ == "__main__":
    main()
