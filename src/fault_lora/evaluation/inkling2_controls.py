"""Step 15d: positive controls, WikiText-2 perplexity and weight-scale statistics for Inkling 2 Mini.

Controls (Task 2; hpc/05a_control_patterns.sbatch for (a), hpc/05_controls.sbatch for all), seed 0, layers 0-19:
  a. adjacent p = 0.5 and p = 1.0, region all: ordinary fault patterns (03a-style generation + 9-check audit)
  b. random_codes: every code replaced by a uniform random 4-bit code. Record (layer, tensor, expert) gets its own
     torch.Generator seeded with RANDOM_SEED_RULE, so the codes of a record do not depend on any other record
  c. zero_codes: every code set to code 0 (+0); every decoded expert weight of layers 0-19 becomes +0
(b) and (c) are deterministic transforms of the packed codes (``TransformedSource``); scales are untouched. Their
per-(layer, tensor) SHA-256 of the transformed packed bytes is recorded (``transform_record``).

Perplexity (Task 4b; hpc/06_ppl.sbatch): WikiText-2 raw test (Salesforce/wikitext at WIKITEXT_REVISION, parquet
SHA-256 pinned), text = "\\n\\n".join(rows) as in the usual Hugging Face recipe, tokenized without special tokens;
the first PPL_WINDOWS non-overlapping windows of PPL_CONTEXT tokens (stride = context). Each window predicts its
tokens 2..context from the tokens before it within the window; perplexity = exp(mean NLL over all predicted tokens).
"""

import hashlib
import math
from pathlib import Path
import time

import torch

from fault_lora.evaluation import inkling2_hpc_tasks as T
from fault_lora.memory import inkling2_faults as ik
from fault_lora.memory import nvfp4_codes as nv

CONTROL_SEED = 0
CONTROL_PROBABILITIES = (0.5, 1.0)
TRANSFORMS = ("random_codes", "zero_codes")
ZERO_CODE = 0                                         # E2M1 code 0 = +0 (level nv.POS_ZERO_LEVEL)
RANDOM_SEED_RULE = "first 8 bytes (little-endian) of sha256('fault_lora.inkling2.control.random_codes.v1|<seed>|<record name>')"
CONTROLS_DIR = "controls"
PPL_DIR = "ppl"
WEIGHT_STATS_DIR = "weight_stats"
WEIGHT_STATS_PROBABILITIES = (0.01, 0.05, 0.20)

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
PPL_CONTEXT = 1024
PPL_WINDOWS = 100                                    # 102,400 tokens; 102,300 predicted
PPL_ADJACENT = (0.05, 0.20)


# ---------------------------------------------------------------- control grid (05a / 05)

def control_grid():
    tasks = [{"kind": "pattern", "mode": "adjacent", "setting": p, "region": "all", "seed": CONTROL_SEED} for p in CONTROL_PROBABILITIES]
    tasks += [{"kind": "transform", "mode": name, "setting": None, "region": "all", "seed": CONTROL_SEED} for name in TRANSFORMS]
    return tasks


def control_task(index):
    tasks = control_grid()
    if not 0 <= index < len(tasks):
        raise IndexError(f"Control index {index} outside 0-{len(tasks) - 1}")
    return dict(tasks[index], index=index)


def pattern_control_indices():
    return [i for i, t in enumerate(control_grid()) if t["kind"] == "pattern"]


def control_name(t):
    if t["kind"] == "pattern":
        return T.task_name(t)                        # adjacent-p0.5-all-seed0: the 03a naming, so patterns/<name>/ is shared
    return f"control-{t['mode'].replace('_', '-')}-{t['region']}-seed{t['seed']}"


# ---------------------------------------------------------------- perplexity / drift grid (06)

def ppl_grid():
    tasks = [{"kind": "clean", "mode": "clean", "setting": None, "region": "all", "seed": None}]
    tasks += [{"kind": "pattern", "mode": "adjacent", "setting": p, "region": "all", "seed": 0} for p in PPL_ADJACENT]
    tasks += control_grid()
    return tasks


def ppl_task(index):
    tasks = ppl_grid()
    if not 0 <= index < len(tasks):
        raise IndexError(f"Perplexity index {index} outside 0-{len(tasks) - 1}")
    return dict(tasks[index], index=index)


def ppl_name(t):
    return "clean" if t["kind"] == "clean" else control_name(t)


# ---------------------------------------------------------------- deterministic code transforms

def random_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f"fault_lora.inkling2.control.random_codes.v1|{seed}|{name}".encode()).digest()[:8], "little") % 2**63


def random_codes(rows, columns, seed, name):
    """[rows, columns] uint8 codes, uniform on 0..15, from the record's own generator."""
    generator = torch.Generator().manual_seed(random_seed(seed, name))
    return torch.randint(0, 16, (rows, columns), dtype=torch.uint8, generator=generator)


def transformed_packed(packed, transform, layer, which, seed):
    """The fused packed uint8 tensor [E, rows, cols/2] after the transform (a new tensor)."""
    if transform == "zero_codes":
        return torch.full_like(packed, ZERO_CODE | (ZERO_CODE << 4))
    if transform == "random_codes":
        out = torch.empty_like(packed)
        experts, rows, half = packed.shape
        for expert in range(experts):
            out[expert] = nv.pack(random_codes(rows, 2 * half, seed, ik.record_name(layer, which, expert)))
        return out
    raise ValueError(f"Unknown transform {transform!r}; choose one of {TRANSFORMS}")


class TransformedSource:
    """A CodeSource whose layers-0-19 expert codes are replaced by a transform; scales and everything else pass through."""

    def __init__(self, source, transform, seed=CONTROL_SEED):
        if transform not in TRANSFORMS:
            raise ValueError(f"Unknown transform {transform!r}")
        self.source, self.transform, self.seed = source, transform, seed
        self.available_layers = source.available_layers
        self._cache = {}

    def get(self, name):
        return self.source.get(name)

    def packed(self, layer, which):
        key = (layer, which)
        if key not in self._cache:
            self._cache = {key: transformed_packed(self.source.packed(layer, which), self.transform, layer, which, self.seed)}
        return self._cache[key]

    def expert_codes(self, layer, which, expert):
        return nv.unpack(self.packed(layer, which)[expert])

    def scales(self, layer, which):
        return self.source.scales(layer, which)


def packed_sha256(packed):
    return hashlib.sha256(packed.contiguous().numpy().tobytes()).hexdigest()


def transform_record(source, transformed, layers, dtype=torch.bfloat16, decode=None):
    """Per (layer, tensor): SHA-256 of the transformed packed bytes, changed codes, code histogram, and the number of
    elements whose decoded value (after the cast to ``dtype``) differs from the clean decode = the expected count for
    the Task 1 check. Also a digest over all checksums, in layer/tensor order."""
    from fault_lora.evaluation.inkling2_reach import _key, clean_decoded

    tensors, digest = {}, hashlib.sha256(f"fault_lora.inkling2.control.{transformed.transform}.v1\n".encode())
    for layer in layers:
        for which in ik.TENSORS:
            new = transformed.packed(layer, which)
            old = source.packed(layer, which)
            sha = packed_sha256(new)
            digest.update(f"{_key(layer, which)}|{sha}\n".encode())
            new_codes, old_codes = nv.unpack(new), nv.unpack(old)
            value_changes = int((clean_decoded(transformed, layer, which, dtype, decode) != clean_decoded(source, layer, which, dtype, decode)).sum())
            tensors[_key(layer, which)] = {"packed_sha256": sha, "source_packed_sha256": packed_sha256(old), "codes": new_codes.numel(),
                                           "changed_codes": int((new_codes != old_codes).sum()), "value_changes_after_cast": value_changes,
                                           "code_counts": torch.bincount(new_codes.reshape(-1).long(), minlength=16).tolist()}
    return {"transform": transformed.transform, "seed": transformed.seed,
            "seed_rule": RANDOM_SEED_RULE if transformed.transform == "random_codes" else None,
            "layers": list(layers), "digest": digest.hexdigest(), "tensors": tensors,
            "totals": {k: sum(t[k] for t in tensors.values()) for k in ("codes", "changed_codes", "value_changes_after_cast")},
            "scales": "untouched (block scale, amax, outer denominator are read from the checkpoint)"}


# ---------------------------------------------------------------- WikiText-2 perplexity

def wikitext_path(data_root, repo_cache="hf-cache"):
    """Local path of the pinned parquet (downloaded by `setup-wikitext` into <RESULTS_DIR>/inputs/hf-cache)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(WIKITEXT_REPO, WIKITEXT_FILE, repo_type="dataset", revision=WIKITEXT_REVISION,
                                cache_dir=str(Path(data_root) / repo_cache)))


def wikitext_text(path):
    import pyarrow.parquet as pq

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != WIKITEXT_SHA256:
        raise ValueError(f"{path}: SHA-256 {digest} differs from the pinned {WIKITEXT_SHA256}")
    rows = pq.read_table(path).column("text").to_pylist()
    return "\n\n".join(rows), {"repo": WIKITEXT_REPO, "revision": WIKITEXT_REVISION, "file": WIKITEXT_FILE, "sha256": digest,
                               "rows": len(rows), "join": "\\n\\n"}


def ppl_token_windows(token_ids, context=None, windows=None):
    context = PPL_CONTEXT if context is None else context
    windows = PPL_WINDOWS if windows is None else windows
    need = context * windows
    if len(token_ids) < need:
        raise ValueError(f"WikiText-2 test has {len(token_ids)} tokens; {need} needed")
    ids = torch.tensor(token_ids[:need], dtype=torch.long).view(windows, context)
    return ids, {"context": context, "stride": context, "windows": windows, "tokens": need, "predicted_tokens": windows * (context - 1),
                 "tokens_in_text": len(token_ids), "tokens_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest()}


@torch.no_grad()
def perplexity(model, windows, device, vocab_chunk_rows=256):
    """exp(mean NLL) over every predicted token of the windows; one window per forward pass, no padding."""
    total_nll, total_tokens = 0.0, 0
    started = time.monotonic()
    per_window = []
    for row in windows:
        ids = row.unsqueeze(0).to(device)
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1]
        targets = ids[0, 1:]
        nll = 0.0
        for start in range(0, logits.shape[0], vocab_chunk_rows):
            part = logits[start:start + vocab_chunk_rows].float()
            nll += float(torch.nn.functional.cross_entropy(part, targets[start:start + vocab_chunk_rows], reduction="sum"))
        per_window.append(nll / targets.numel())
        total_nll += nll
        total_tokens += targets.numel()
        del logits
    mean = total_nll / total_tokens
    return {"perplexity": math.exp(mean), "mean_nll": mean, "predicted_tokens": total_tokens, "window_mean_nll": per_window,
            "seconds": time.monotonic() - started}


# ---------------------------------------------------------------- Task 3 on CPU

@torch.no_grad()
def weight_stats(source, patterns, layers=None, dtype=torch.bfloat16, decode=None):
    """Per layer and overall: mean |w| and RMS of the clean decoded experts; for each pattern, relative Frobenius error
    ||W_faulty - W_clean|| / ||W_clean|| and mean |change| per fault (decoded ``dtype`` units, i.e. after the cast)
    over mean |w|. Every faulty weight is decoded from regenerated, checksum-verified transitions (ik.faulty_decoded)."""
    from fault_lora.evaluation.inkling2_reach import _key, clean_decoded

    layers = tuple(ik.FAULT_LAYERS if layers is None else layers)
    clean_stats, per_pattern = {}, {name: {} for name in patterns}
    for layer in layers:
        for which in ik.TENSORS:
            clean = clean_decoded(source, layer, which, dtype, decode).double()
            clean_stats[_key(layer, which)] = {"elements": clean.numel(), "sum_abs": float(clean.abs().sum()), "sum_sq": float(clean.square().sum())}
            for name, pattern in patterns.items():
                if layer not in pattern["layers"]:
                    per_pattern[name][_key(layer, which)] = {"sum_sq_diff": 0.0, "sum_abs_diff": 0.0, "differing": 0, "faults": 0}
                    continue
                faulty = ik.faulty_decoded(source, pattern, layer, which, dtype, decode=decode).double()
                d = faulty - clean
                faults = sum(pattern["records"][ik.record_name(layer, which, e)]["faults"] for e in range(pattern["num_experts"]))
                per_pattern[name][_key(layer, which)] = {"sum_sq_diff": float(d.square().sum()), "sum_abs_diff": float(d.abs().sum()),
                                                        "differing": int((d != 0).sum()), "faults": faults}
                del faulty, d
            del clean

    def summarize(keys, diffs=None):
        n = sum(clean_stats[k]["elements"] for k in keys)
        sa = sum(clean_stats[k]["sum_abs"] for k in keys)
        sq = sum(clean_stats[k]["sum_sq"] for k in keys)
        out = {"elements": n, "mean_abs_w": sa / n, "rms_w": math.sqrt(sq / n)}
        if diffs is not None:
            f = sum(diffs[k]["faults"] for k in keys)
            dsq = sum(diffs[k]["sum_sq_diff"] for k in keys)
            dab = sum(diffs[k]["sum_abs_diff"] for k in keys)
            per_fault = dab / f if f else 0.0
            out.update({"faults": f, "differing_elements": sum(diffs[k]["differing"] for k in keys),
                        "relative_frobenius_error": math.sqrt(dsq / sq) if sq else None,
                        "mean_abs_change_per_fault": per_fault, "mean_abs_change_per_fault_over_mean_abs_w": per_fault / (sa / n) if sa else None})
        return out

    keys_of = {layer: [_key(layer, w) for w in ik.TENSORS] for layer in layers}
    every = [k for ks in keys_of.values() for k in ks]
    return {"units": f"decoded weights after the cast to {dtype} (nvfp4 decode {nv.check_decode(decode)})",
            "clean": {"overall": summarize(every), "by_layer": {str(l): summarize(ks) for l, ks in keys_of.items()},
                      "by_tensor": {k: summarize([k]) for k in every}},
            "patterns": {name: {"seed": p["seed"], "mode": p["mode"], "fault_probability": p.get("fault_probability"),
                                "overall": summarize(every, per_pattern[name]),
                                "by_layer": {str(l): summarize(ks, per_pattern[name]) for l, ks in keys_of.items()}}
                         for name, p in patterns.items()}}
