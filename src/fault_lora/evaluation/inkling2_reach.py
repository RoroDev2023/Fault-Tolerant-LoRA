"""Step 15d Task 1: prove that the faults reached the model object that is evaluated.

After the faulty weights are built and BEFORE evaluation:

1. ``ExpectedChanges`` (an ``on_entry`` hook of ``build_faulty_weights``) counts, per (layer, tensor), the faults
   whose decoded value changes AFTER the cast to the parameter dtype (bf16). The decoded value of a cell is computed
   exactly as ``nvfp4_codes.decode_codes`` does: (E2M1[level] * block_scale) * (amax / denominator) in float32, with
   the scales as the decode variant uses them, then one cast. -0 <-> +0 flips, and faults whose two values round to
   the same bf16 number (e.g. in a block whose scale is 0), do not change a value; they are counted separately.
2. ``reach_check`` decodes the CLEAN codes again on CPU (independent of the model), and compares them with the LIVE
   expert parameters (``gate_up_proj`` / ``down_proj`` of layers 0-19) of the model object: number of elements whose
   value differs (by value, so -0 == +0), plus weight-scale statistics (mean |w|, RMS, Frobenius norms). The live
   count must equal the expected count, tensor by tensor; ``require_reached`` raises ``ReachCheckError`` if 0
   elements differ while value-changing faults > 0.
3. ``forward_probe`` runs fixed prompts one at a time (no padding) and returns full-vocabulary next-token logits and
   the last hidden state (the input of ``lm_head`` at the last prompt token, i.e. the text model's
   ``last_hidden_state`` after its final norm), both float32 on CPU. ``compare_probe`` gives max |logit diff| and
   per-prompt cosine similarity vs the clean probe taken from the SAME model object before the faulty build.
"""

import math
import re

import torch

from fault_lora.memory import inkling2_faults as ik
from fault_lora.memory import nvfp4_codes as nv

TASK1_PROMPTS = 5          # logits vs clean (Task 1)
DRIFT_PROMPTS = 20         # hidden-state cosine (Task 4c); the first TASK1_PROMPTS are the Task 1 prompts


class ReachCheckError(RuntimeError):
    """Faults were applied to the codes but did not reach the evaluated model."""


def _key(layer, which):
    return f"layer{layer:02d}.{which}"


class ExpectedChanges:
    """``on_entry(layer, which, expert, entry)`` hook: value-changing faults after the cast, per (layer, tensor)."""

    def __init__(self, source, dtype=torch.bfloat16, decode=None):
        self.source, self.dtype, self.decode = source, dtype, nv.check_decode(decode)
        self.values = torch.tensor(nv.LEVEL_VALUES, dtype=torch.float32)
        self.counts = {}
        self._scales = None

    def __call__(self, layer, which, expert, entry):
        if self._scales is None or self._scales[0] != (layer, which):
            scale, amax, denominator = self.source.scales(layer, which)
            self._scales = ((layer, which), *nv.decode_scales(scale, amax, denominator, self.dtype, decode=self.decode))
        _, scale, factor = self._scales
        positions = entry["positions"]
        block = scale[expert].reshape(-1)[positions // nv.BLOCK]
        before = ((self.values[entry["before_levels"].long()] * block) * factor[expert]).to(self.dtype)
        after = ((self.values[entry["after_levels"].long()] * block) * factor[expert]).to(self.dtype)
        changed = int((before != after).sum())
        c = self.counts.setdefault(_key(layer, which), {"faults": 0, "value_changes_after_cast": 0})
        c["faults"] += positions.numel()
        c["value_changes_after_cast"] += changed


def chain(*hooks):
    """One on_entry hook that calls each non-None hook in order."""
    hooks = [h for h in hooks if h is not None]

    def hook(layer, which, expert, entry):
        for h in hooks:
            h(layer, which, expert, entry)
    return hook


def clean_decoded(source, layer, which, dtype, decode=None):
    """Clean weight of one fused tensor in transformers' layout, decoded on CPU from the source codes."""
    scale, amax, denominator = source.scales(layer, which)
    value = nv.decode_packed(source.packed(layer, which), scale, amax, denominator, dtype, decode=decode)
    return nv.deinterleave_gate_up(value) if which == "w13" else value


def parameter_names(model, layer):
    """Qualified names of the two live expert parameters of a layer (proof of which tensors were checked)."""
    params = ik.expert_parameters(model, layer)
    ids = {id(p): w for w, p in params.items()}
    return {ids[id(p)]: name for name, p in model.named_parameters() if id(p) in ids}


@torch.no_grad()
def compare_tensor(live, clean, chunk=8):
    """Element statistics of live vs clean, expert chunk by expert chunk on live's device."""
    if tuple(live.shape) != tuple(clean.shape):
        raise ReachCheckError(f"Live parameter {tuple(live.shape)} vs clean decode {tuple(clean.shape)}")
    s = {"elements": live.numel(), "differing": 0, "nonfinite_live": 0, "sum_abs_clean": 0.0, "sum_sq_clean": 0.0,
         "nonzero_clean": 0, "sum_abs_diff": 0.0, "sum_sq_diff": 0.0, "max_abs_diff": 0.0, "sum_sq_live": 0.0}
    for start in range(0, live.shape[0], chunk):
        a = live[start:start + chunk]
        b = clean[start:start + chunk].to(a.device)
        s["differing"] += int((a != b).sum())          # by value: -0 == +0
        s["nonfinite_live"] += int((~torch.isfinite(a)).sum())
        af, bf = a.double(), b.double()
        d = af - bf
        s["sum_abs_clean"] += float(bf.abs().sum())
        s["sum_sq_clean"] += float(bf.square().sum())
        s["sum_sq_live"] += float(af.square().sum())
        s["nonzero_clean"] += int((b != 0).sum())
        s["sum_abs_diff"] += float(d.abs().sum())
        s["sum_sq_diff"] += float(d.square().sum())
        if d.numel():
            s["max_abs_diff"] = max(s["max_abs_diff"], float(d.abs().max()))
    return s


def _derived(s, faults=None):
    n = s["elements"]
    out = {"mean_abs_w": s["sum_abs_clean"] / n, "rms_w": math.sqrt(s["sum_sq_clean"] / n),
           "frobenius_clean": math.sqrt(s["sum_sq_clean"]), "frobenius_diff": math.sqrt(s["sum_sq_diff"]),
           "relative_frobenius_error": math.sqrt(s["sum_sq_diff"] / s["sum_sq_clean"]) if s["sum_sq_clean"] else None,
           "mean_abs_diff_per_differing_element": s["sum_abs_diff"] / s["differing"] if s["differing"] else 0.0}
    if faults is not None:
        out["faults"] = faults
        out["mean_abs_change_per_fault"] = s["sum_abs_diff"] / faults if faults else 0.0
        out["mean_abs_change_per_fault_over_mean_abs_w"] = (out["mean_abs_change_per_fault"] / out["mean_abs_w"]
                                                             if faults and out["mean_abs_w"] else 0.0)
    return out


def pattern_faults_by_tensor(pattern):
    """{layerLL.which: faults} from a pattern's per-record counts."""
    out = {}
    for name in pattern["record_order"]:
        layer, which, _ = ik.parse_record_name(name)
        out[_key(layer, which)] = out.get(_key(layer, which), 0) + pattern["records"][name]["faults"]
    return out


@torch.no_grad()
def reach_check(model, source, expected, *, faults=None, decode=None, layers=None, expected_rule=""):
    """Compare the live expert parameters of layers 0-19 (default ik.FAULT_LAYERS) with the clean decode.

    ``expected``: {layerLL.which: number of elements whose bf16 value the faults change}; a missing key means 0.
    ``faults``: optional {layerLL.which: faults (value-changing or not)} for the per-fault statistics.
    Returns a JSON-ready record; does not raise on a mismatch (``require_reached`` decides).
    """
    layers = tuple(ik.FAULT_LAYERS if layers is None else layers)
    faults = faults or {}
    tensors, totals = {}, {}
    for layer in layers:
        params = ik.expert_parameters(model, layer)
        names = parameter_names(model, layer)
        for which in ik.TENSORS:
            live = params[which].detach()
            clean = clean_decoded(source, layer, which, live.dtype, decode)
            s = compare_tensor(live, clean)
            key = _key(layer, which)
            exp = int(expected.get(key, 0))
            tensors[key] = {"parameter": names.get(which), "dtype": str(live.dtype), "device": str(live.device),
                            "expected_value_changes": exp, "match": s["differing"] == exp, **s,
                            **_derived(s, faults.get(key))}
            for k, v in s.items():
                totals[k] = (max(totals.get(k, 0.0), v) if k == "max_abs_diff" else totals.get(k, 0) + v)
            del clean
    expected_total = sum(t["expected_value_changes"] for t in tensors.values())
    fault_total = sum(faults.values()) if faults else None
    by_layer = {}
    for layer in layers:
        parts = [tensors[_key(layer, w)] for w in ik.TENSORS]
        s = {k: sum(p[k] for p in parts) for k in ("elements", "differing", "sum_abs_clean", "sum_sq_clean", "sum_abs_diff",
                                                   "sum_sq_diff", "nonzero_clean")}
        f = sum(faults.get(_key(layer, w), 0) for w in ik.TENSORS) if faults else None
        by_layer[str(layer)] = {"differing": s["differing"], "expected_value_changes": sum(p["expected_value_changes"] for p in parts),
                                **_derived(dict(s, sum_sq_live=0.0), f)}
    mismatches = [k for k, t in tensors.items() if not t["match"]]
    return {"rule": "live expert parameter != clean CPU decode, compared by value (-0 == +0), per element",
            "expected_rule": expected_rule, "layers": list(layers),
            "elements": totals["elements"], "differing_elements": totals["differing"], "expected_value_changes": expected_total,
            "faults": fault_total, "all_tensors_match": not mismatches, "mismatched_tensors": mismatches,
            "nonfinite_live": totals["nonfinite_live"], "overall": _derived(totals, fault_total), "by_layer": by_layer,
            "tensors": tensors, "decode": nv.check_decode(decode)}


def require_reached(reach, probe=None):
    """Raise ReachCheckError when value-changing faults exist but no live element differs (Task 1's failure rule),
    or when elements differ but the logits on the probe prompts are bit-for-bit unchanged."""
    problems = []
    if reach["expected_value_changes"] > 0 and reach["differing_elements"] == 0:
        problems.append(f"{reach['expected_value_changes']:,} value-changing faults, but 0 live expert elements differ from the clean decode")
    if probe is not None and reach["differing_elements"] > 0 and probe["max_abs_logit_diff"] == 0.0:
        problems.append(f"{reach['differing_elements']:,} live expert elements differ, but the logits of {probe['prompts']} prompts are unchanged")
    if problems:
        raise ReachCheckError("FAULTS DID NOT REACH THE EVALUATED MODEL: " + "; ".join(problems))


def _output_embeddings(model):
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if head is None:
        for name, module in model.named_modules():
            if re.search(r"(^|\.)lm_head$", name):
                return module
        raise ValueError("Model has no lm_head")
    return head


@torch.no_grad()
def forward_probe(model, sequences, device):
    """Per prompt (no padding): next-token logits [n, vocab] and last hidden state [n, hidden], float32 on CPU."""
    head = _output_embeddings(model)
    captured = []
    handle = head.register_forward_pre_hook(lambda module, args: captured.append(args[0][0, -1].float().cpu()))
    logits = []
    try:
        for seq in sequences:
            ids = torch.tensor([seq], device=device)
            logits.append(model(input_ids=ids, logits_to_keep=1, use_cache=False).logits[0, -1].float().cpu())
    finally:
        handle.remove()
    if len(captured) != len(sequences):
        raise RuntimeError(f"lm_head hook saw {len(captured)} calls for {len(sequences)} prompts")
    return {"logits": torch.stack(logits), "hidden": torch.stack(captured)}


def compare_probe(clean, faulty, task1_prompts=TASK1_PROMPTS):
    """Task 1 logits (first task1_prompts) and Task 4c cosine (all prompts) of faulty vs clean probes."""
    n = clean["logits"].shape[0]
    k = min(task1_prompts, n)
    diff = (clean["logits"][:k] - faulty["logits"][:k]).abs()
    per_prompt = diff.amax(dim=-1).tolist()
    argmax = (clean["logits"][:k].argmax(-1) == faulty["logits"][:k].argmax(-1)).tolist()
    cos = torch.nn.functional.cosine_similarity(clean["hidden"].double(), faulty["hidden"].double(), dim=-1).tolist()
    return {"prompts": k, "max_abs_logit_diff": float(diff.max()) if diff.numel() else 0.0, "max_abs_logit_diff_per_prompt": per_prompt,
            "argmax_unchanged": sum(argmax), "max_abs_clean_logit": float(clean["logits"][:k].abs().max()),
            "hidden_prompts": n, "hidden_cosine": cos, "hidden_cosine_mean": sum(cos) / n if n else None,
            "hidden_cosine_min": min(cos) if cos else None,
            "hidden_definition": "input of lm_head at the last prompt token (text model last_hidden_state after its final norm), float32",
            "hidden_relative_l2_change": [float((f - c).norm() / c.norm()) if float(c.norm()) else None
                                          for c, f in zip(clean["hidden"].double(), faulty["hidden"].double())]}


def probe_prompts(sets, encode, tokenizer, prompt_format, count=DRIFT_PROMPTS):
    """The fixed probe prompts: the first ``count`` sentences of sst2-validation-872 in the chosen prompt format."""
    from fault_lora.evaluation.inkling2_hpc_tasks import TEST_SETS

    sentences = sets["datasets"][TEST_SETS[0]][0][:count]
    return encode(sentences, tokenizer, prompt_format, sets["demonstrations"]), {
        "source": f"first {len(sentences)} sentences of {TEST_SETS[0]}", "prompt_format": prompt_format,
        "task1_prompts": f"the first {min(TASK1_PROMPTS, len(sentences))} of these"}
