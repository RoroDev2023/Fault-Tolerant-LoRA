"""Step 15c: shared pieces of the Inkling 2 Mini HPC runs (run records, model loading, evaluation, faulty weights).

Results layout under $RESULTS_DIR/inkling2/:
  setup/setup.json            checkpoint and dataset files, sizes and SHA-256 (hpc/00_setup.sh)
  setup/kernels.json          pinned hub kernels: revisions, file digests, refs (hpc/00b_prefetch_kernels.sbatch)
  diag/decode_diag.json       01b: our NVFP4 decode variants vs the tensors from_pretrained produced
  load_check/                 01: logits of transformers' load vs our code path
  clean/                      02: prompt_choice.json, clean_eval.json, margins_*.json, gate.json, benchmark_*.json
  patterns/<task name>/       03a (CPU): pattern.json, audit.json, record.json (per-layer SHA-256 checksums)
  faults/<task name>/         03b (GPU): result.json, margins_*.json
                              (deprecated single job 03: also pattern.json and audit.json here)
  summary/                    04: tasks.csv, summary.csv/json/md
"""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import time

import torch

from fault_lora.memory import inkling2_faults as ik
from fault_lora.memory import nvfp4_codes as nv

REPO_ID = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
WEIGHT_FILE = "model-00001-of-00001.safetensors"
SKIPPED_FILES = ("mtp.safetensors",)            # multi-token-prediction head; transformers does not load it
DATASETS = {"stanfordnlp/sst2": ("8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
                                 ["data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet",
                                  "data/test-00000-of-00001.parquet"]),
            "SetFit/sst2": ("00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0", ["train.jsonl", "dev.jsonl", "test.jsonl"])}
GATE_ACCURACY = 0.80
GATE_SET = "sst2-validation-872"
BF16_RELATIVE_STEP = 2.0 ** -7                 # one bf16 ulp relative to the value (8 significant bits)
LOAD_CHECK_PROMPTS_PER_FORMAT = 10
REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def results_base(results_dir=None):
    return Path(results_dir or os.environ["RESULTS_DIR"]) / "inkling2"


def data_root(results_dir=None):
    """Downloaded SST-2 files: <RESULTS_DIR>/inputs, laid out like the local project (data/hf-cache/hub/...)."""
    return Path(results_dir or os.environ["RESULTS_DIR"]) / "inputs"


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error.__class__.__name__}"


def kernels_record(stage):
    """Pinned hub kernels (repo, revision, file digest, refs). Fails for every stage except setup / prefetch when a
    kernel is missing or not at its pinned revision (fault_lora.evaluation.inkling2_kernels)."""
    from fault_lora.evaluation import inkling2_kernels as K

    if stage in K.NO_CHECK_STAGES:
        return K.short_record(K.kernel_provenance())
    return K.short_record(K.require_kernels())


def require_kernels():
    from fault_lora.evaluation import inkling2_kernels as K

    return K.require_kernels()


def run_record(stage, *, seeds=None, inputs=None, extra=None, decode=None):
    """Provenance of one run: code, packages, hub kernels, NVFP4 decode variant, hardware, seeds, input hashes."""
    record = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "host": socket.gethostname(),
              "python": platform.python_version(), "platform": platform.platform(),
              "git": {"commit": _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
                      "branch": _run(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"]),
                      "dirty": _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"]).splitlines()},
              "packages": {d.metadata["Name"]: d.version for d in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower())},
              "torch": {"version": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None},
              "slurm": {k: v for k, v in os.environ.items() if k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK")},
              "seeds": seeds or {}, "inputs": inputs or {}, "kernels": kernels_record(stage),
              "expert_decode": nv.decode_record(decode)}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        record["gpu"] = {"name": props.name, "total_memory_bytes": props.total_memory, "capability": f"{props.major}.{props.minor}",
                         "count_visible": torch.cuda.device_count(),
                         "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])}
    else:
        record["gpu"] = None
    if extra:
        record.update(extra)
    return record


def load_setup(results_dir=None):
    path = results_base(results_dir) / "setup" / "setup.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run hpc/00_setup.sh first")
    return json.loads(path.read_text())


def checkpoint_inputs(setup, *, rehash=False):
    """Check the snapshot files against setup.json (size always; SHA-256 when rehash); return their hashes."""
    snapshot = Path(setup["snapshot"])
    files = {}
    for name, info in setup["model_files"].items():
        path = snapshot / name
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"{path}: size {path.stat().st_size} differs from setup ({info['bytes']})")
        if rehash and sha256_file(path) != info["sha256"]:
            raise ValueError(f"{path}: SHA-256 differs from setup")
        files[name] = info["sha256"]
    return {"repo": REPO_ID, "revision": REVISION, "snapshot": str(snapshot), "files_sha256": files,
            "rehashed_in_this_run": rehash}


def require_gpu(min_bytes=79e9):
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device visible")
    total = torch.cuda.get_device_properties(0).total_memory
    if total < min_bytes:
        raise RuntimeError(f"GPU has {total / 1e9:.1f} GB; these runs need an 80 GB GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU without bf16 support")
    return torch.device("cuda:0")


def load_model(snapshot, device):
    """transformers' own load: Inkling2LoopForConditionalGeneration (the class its Inkling checkpoint conversion
    targets), bf16, experts dequantized on load. Only text is fed to it."""
    from transformers import Inkling2LoopForConditionalGeneration

    started = time.monotonic()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(snapshot, dtype=torch.bfloat16, device_map={"": device.index or 0})
    model.eval()
    model.requires_grad_(False)
    return model, time.monotonic() - started


def load_tokenizer(snapshot):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot)


def code_source(snapshot, stack):
    from safetensors import safe_open

    return ik.CodeSource(stack.enter_context(safe_open(str(Path(snapshot) / WEIGHT_FILE), framework="pt")))


def load_sets(results_dir=None):
    from fault_lora.evaluation.inkling2_sst2 import load_sst2_sets

    root = data_root(results_dir)
    return load_sst2_sets(root, cache_dir=root / "hf-datasets-cache", reference_root=REPO_ROOT / "hpc" / "sst2_reference")


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory(device):
    if device.type != "cuda":
        return {"max_allocated_bytes": None, "max_reserved_bytes": None, "note": f"no CUDA peak on {device.type}"}
    return {"max_allocated_bytes": torch.cuda.max_memory_allocated(device), "max_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def gigabytes(value):
    return "n/a" if value is None else f"{value / 1e9:.2f} GB"


@torch.no_grad()
def last_logits(model, sequences, device):
    """Full-vocabulary next-token logits (float32, CPU), one prompt at a time (no padding)."""
    out = []
    for seq in sequences:
        ids = torch.tensor([seq], device=device)
        logits = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float().cpu()
        out.append(logits)
    return torch.stack(out)


def bit_equal(a, b):
    """Same shape, dtype and bits (so -0 != +0 and NaN payloads count)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return bool(torch.equal(a.contiguous().view(view), b.contiguous().view(view)))


def compare_logits(reference, candidate):
    diff = (reference - candidate).abs()
    bound = BF16_RELATIVE_STEP * max(1.0, float(reference.abs().max()))
    argmax_same = (reference.argmax(-1) == candidate.argmax(-1)).tolist()
    return {"max_abs_diff": float(diff.max()), "bound": bound, "within_bound": float(diff.max()) <= bound,
            "argmax_matches": sum(argmax_same), "prompts": len(argmax_same), "argmax_all_match": all(argmax_same),
            "max_abs_logit": float(reference.abs().max())}


def chosen_format(results_dir=None):
    path = results_base(results_dir) / "clean" / "prompt_choice.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run hpc/02_clean.sbatch first")
    return json.loads(path.read_text())


def require_gate(results_dir=None):
    base = results_base(results_dir)
    check = base / "load_check" / "load_check.json"
    if not check.exists() or not json.loads(check.read_text())["passed"]:
        raise RuntimeError(f"{check} missing or failed: the load check must pass first")
    gate = base / "clean" / "gate.json"
    if not gate.exists():
        raise RuntimeError(f"{gate} missing: run hpc/02_clean.sbatch first")
    value = json.loads(gate.read_text())
    if not value["passed"] and os.environ.get("INKLING2_IGNORE_GATE") != "1":
        raise RuntimeError(f"Clean {GATE_SET} accuracy {value['accuracy']:.4f} < {GATE_ACCURACY}: later stages are stopped. "
                           "Look at results/inkling2/clean first; set INKLING2_IGNORE_GATE=1 to run anyway.")
    return value


def encode(sentences, tokenizer, prompt_format, demonstrations):
    from fault_lora.evaluation.inkling2_sst2 import prompt_ids

    return prompt_ids(sentences, tokenizer, prompt_format, demonstrations)


def evaluate(model, tokenizer, sets, names, prompt_format, label_ids, pad_id, device, batch_size=16):
    from fault_lora.evaluation.inkling2_sst2 import score

    results = {}
    for name in names:
        sentences, labels = sets["datasets"][name]
        ids = encode(sentences, tokenizer, prompt_format, sets["demonstrations"])
        started = time.monotonic()
        result = score(model, ids, labels, label_ids, pad_id, batch_size=batch_size, device=device)
        synchronize(device)
        lengths = sorted(len(s) for s in ids)
        results[name] = {"accuracy": result.accuracy, "num_correct": round(result.accuracy * result.num_examples),
                         "num_examples": result.num_examples, "ties": result.ties, "seconds": time.monotonic() - started,
                         "prompt_tokens_mean": sum(lengths) / len(lengths), "prompt_tokens_median": lengths[len(lengths) // 2],
                         "prompt_tokens_max": lengths[-1], "margins": result.margins, "predictions": result.predictions,
                         "labels": list(labels)}
    return results


def save_margins(directory, results):
    """margins_<set>.json per set (per-example margin, prediction, label); returns the accuracy-only view."""
    for name, value in results.items():
        write_json(Path(directory) / f"margins_{name}.json",
                   {"set": name, "margin": "logp(' positive') - logp(' negative')", "margins": value["margins"],
                    "predictions": value["predictions"], "labels": value["labels"]})
    return {name: {k: v for k, v in value.items() if k not in ("margins", "predictions", "labels")} for name, value in results.items()}


class FaultChange:
    """Per-region counts and |change| of decoded weight values (float32, before the bf16 cast) caused by faults.

    change = (E2M1[after] - E2M1[before]) * block_scale * amax / denominator at each faulted cell, with the scales
    as the decode variant uses them (default: rounded to bf16 first, as transformers does). A -0/+0 flip
    is a fault with change 0 and is also counted separately.
    """

    def __init__(self, source, decode=None):
        self.source = source
        self.decode = nv.check_decode(decode)
        self.values = torch.tensor(nv.LEVEL_VALUES, dtype=torch.float32)
        self.stats = {}
        self._scales = None

    def _region(self, layer):
        return "looped" if layer in ik.REGIONS["looped"] else "nonlooped"

    def __call__(self, layer, which, expert, entry):
        if self._scales is None or self._scales[0] != (layer, which):
            scale, amax, denominator = self.source.scales(layer, which)
            self._scales = ((layer, which), *nv.decode_scales(scale, amax, denominator, decode=self.decode))
        _, scale, factor = self._scales
        positions = entry["positions"]
        before, after = entry["before_levels"].long(), entry["after_levels"].long()
        block = scale[expert].reshape(-1)[positions // nv.BLOCK]
        change = ((self.values[after] - self.values[before]) * block * factor[expert]).abs()
        flips = ((before == nv.NEG_ZERO_LEVEL) | (before == nv.POS_ZERO_LEVEL)) & ((after == nv.NEG_ZERO_LEVEL) | (after == nv.POS_ZERO_LEVEL))
        for region in (self._region(layer), "all"):
            s = self.stats.setdefault(region, {"faults": 0, "zero_sign_flips": 0, "value_changes": 0, "sum_abs_change": 0.0, "max_abs_change": 0.0})
            s["faults"] += positions.numel()
            s["zero_sign_flips"] += int(flips.sum())
            s["value_changes"] += int((~flips).sum())
            s["sum_abs_change"] += float(change.double().sum())
            if change.numel():
                s["max_abs_change"] = max(s["max_abs_change"], float(change.max()))

    def summary(self, regions=("all",)):
        out = {}
        empty = {"faults": 0, "zero_sign_flips": 0, "value_changes": 0, "sum_abs_change": 0.0, "max_abs_change": 0.0}
        for region in sorted(set(regions) | set(self.stats)):
            s = self.stats.get(region, empty)
            out[region] = dict(s, mean_abs_change_per_fault=s["sum_abs_change"] / s["faults"] if s["faults"] else 0.0,
                               mean_abs_change_per_value_change=s["sum_abs_change"] / s["value_changes"] if s["value_changes"] else 0.0)
        return out


def pattern_digest(pattern):
    """One checksum over every record's regeneration checksum (in record order)."""
    digest = hashlib.sha256(b"fault_lora.inkling2.pattern_digest.v1\n")
    for name in pattern["record_order"]:
        record = pattern["records"][name]
        digest.update(f"{name}|{record['derived_seed']}|{record['source_fingerprint']}|{record['transitions_sha256']}\n".encode())
    return digest.hexdigest()


def build_faulty_weights(model, source, pattern, on_entry=None, *, decode=None):
    """Regenerate (checksum-verified), apply to the codes, decode and copy into the model; layers outside the pattern
    stay as loaded.

    ``on_entry(layer, which, expert, entry)``, if given, also sees every regenerated record (after the statistics).
    ``decode``: nvfp4_codes decode variant (None = default, bit-identical to from_pretrained).
    """
    change = FaultChange(source, decode)

    def hook(layer, which, expert, entry):
        change(layer, which, expert, entry)
        if on_entry is not None:
            on_entry(layer, which, expert, entry)

    started = time.monotonic()
    ik.write_expert_weights(model, source, pattern["layers"], pattern, on_entry=hook, decode=decode)
    regions = {"all"} | {change._region(layer) for layer in pattern["layers"]}
    summary = change.summary(regions)
    totals = pattern["totals"]
    if summary["all"]["faults"] != totals["faults"] or summary["all"]["zero_sign_flips"] != totals["zero_sign_flips"]:
        raise ValueError("Applied faults differ from the pattern totals")
    return summary, time.monotonic() - started
