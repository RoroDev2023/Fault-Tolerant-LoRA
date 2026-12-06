"""Step 13a budget estimate for models with no saved encoding (Inkling 2 Mini).

fault_rate_estimate.py is pinned by hash in the Step 13b/14a/14b run records, so it is
left untouched. This module adds inventory models on top of it:

- The weight count of the default fault scope comes from a committed architecture
  inventory (configs/inkling2_mini_inventory.json, written by scripts/inspect_inkling2.py
  from the model config and checkpoint headers; no weights are read).
- Tensors outside that scope (token embedding, lm_head, other small text-path matrices)
  are reported separately with their own cells and fit, like TinyBERT Condition B.
- There is no clustered encoding, so level use is uniform only and codebook storage is
  not counted.

Every other model goes straight to fault_rate_estimate.main, unchanged. For inventory
models the same main runs with four module attributes swapped for the duration of the
call (MODELS, load_model_source, build_report, render), so the CLI, settings checks,
fault tables, run directories and file formats are exactly those of Step 13a.
"""

import contextlib
import json
from pathlib import Path
import sys

from fault_lora.memory import fault_rate_estimate as base

INVENTORIES = {"inkling2-mini": "configs/inkling2_mini_inventory.json"}
PRIMARY_SCOPE = "text_matrices"
SEPARATE_SCOPES = ("token_embedding", "lm_head", "other_text_matrices")
MODELS = base.MODELS[:-1] + tuple(INVENTORIES) + base.MODELS[-1:]


def requested_model(argv):
    for i, arg in enumerate(argv):
        if arg == "--model" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--model="):
            return arg.split("=", 1)[1]
    return None


def load_inventory_source(model, root, clusters):
    """Weight count of the default scope from the inventory; the other scopes ride along in 'extra'."""
    base.index_bits(clusters)
    path = Path(root) / INVENTORIES[model]
    inventory = json.loads(path.read_text())
    if inventory.get("model") != model:
        raise ValueError(f"{path} is an inventory for {inventory.get('model')!r}, not {model!r}")
    scopes = inventory["budget_scopes"]
    primary = scopes[PRIMARY_SCOPE]
    if primary["num_weights"] != sum(c["num_weights"] for c in primary["components"].values()):
        raise ValueError(f"{path}: {PRIMARY_SCOPE} components do not add up")
    separate = {name: {key: scopes[name][key] for key in ("description", "num_weights", "num_tensors")} for name in SEPARATE_SCOPES}
    separate["scope_plus_embedding_and_lm_head"] = {
        "description": f"{PRIMARY_SCOPE} + token_embedding + lm_head",
        "num_weights": sum(scopes[name]["num_weights"] for name in (PRIMARY_SCOPE, "token_embedding", "lm_head")),
        "num_tensors": sum(scopes[name]["num_tensors"] for name in (PRIMARY_SCOPE, "token_embedding", "lm_head"))}
    return {"model": model, "num_weights": primary["num_weights"], "codebook_bits": None, "occupancy": None, "encoding": None,
            "note": f"Weight count of scope {PRIMARY_SCOPE} from the architecture inventory (no clustered encoding exists, so level use "
                    "is uniform only; codebook storage depends on the clustering granularity, not chosen yet).",
            "extra": {"inventory": {"path": INVENTORIES[model], "sha256": base.file_sha256(path), "repo": inventory["repo"],
                                    "revision": inventory["revision"], "transformers_version": inventory["transformers_version"],
                                    "code_sha256": base.file_sha256(Path(__file__))},
                      "scope": {"name": PRIMARY_SCOPE, "description": primary["description"], "num_tensors": primary["num_tensors"],
                                "components": primary["components"],
                                "num_expert_matrices_if_split_per_expert": primary.get("num_expert_matrices_if_split_per_expert")},
                      "separately_reported": separate}}


def separate_scope_report(source, clusters, budgets):
    extra = source["extra"]
    separate = {}
    for name, item in extra["separately_reported"].items():
        storage = base.storage_rows(item["num_weights"], clusters)
        separate[name] = {**item, "storage": storage, "budgets": {f"{mb:g}": base.budget_rows(storage, mb) for mb in budgets}}
    return {"inventory": extra["inventory"], "scope": extra["scope"], "separately_reported": separate}


def render_separate(info):
    scope = info["scope"]
    parts = ", ".join(f"{name} {item['num_weights']:,}" for name, item in scope["components"].items())
    lines = ["", f"Scope = {scope['name']}: {parts} ({scope['num_tensors']} tensors; experts stored as fused 3-D tensors, "
                 f"{scope['num_expert_matrices_if_split_per_expert']:,} matrices if split per expert).",
             f"Source: {info['inventory']['path']} ({info['inventory']['repo']} @ {info['inventory']['revision'][:12]}).",
             "", "Reported separately (not in the scope): min MB for b = 1/2/3/4, and fewest bits/cell that fit per budget:",
             f"{'':<34} {'weights':>16}  {'min MB slc-area':>38}  {'min MB capacity':>38}"]
    for name, item in info["separately_reported"].items():
        slc = "/".join(f"{s['min_budget_mb']['slc-area']:,.1f}" for s in item["storage"])
        cap = "/".join(f"{s['min_budget_mb']['capacity']:,.1f}" for s in item["storage"])
        lines.append(f"{name:<34} {item['num_weights']:>16,}  {slc:>38}  {cap:>38}")
        fits = []
        for mb, rows in item["budgets"].items():
            fewest = {m: next(r["fewest_levels_that_fit"] for r in rows if r["budget_meaning"] == m) for m in base.MEANINGS}
            fits.append(f"{mb} MB {fewest['slc-area'] or 'NO'}/{fewest['capacity'] or 'NO'}")
        lines.append(f"{'':<34} fewest b (slc-area/capacity): " + "; ".join(fits))
    return lines


@contextlib.contextmanager
def inventory_models():
    """Teach fault_rate_estimate.main the inventory models for the duration of one call."""
    original = {name: getattr(base, name) for name in ("MODELS", "load_model_source", "build_report", "render")}

    def load_model_source(model, config, root, *, num_weights=None, clusters=16):
        if model in INVENTORIES:
            if num_weights is not None:
                raise ValueError("--num-weights is only for --model custom")
            return load_inventory_source(model, root, clusters)
        return original["load_model_source"](model, config, root, num_weights=num_weights, clusters=clusters)

    def build_report(settings, source):
        report = original["build_report"](settings, source)
        if source.get("extra"):
            budgets = sorted({settings["budget_mb"], *settings["compare_budgets_mb"]})
            report["budget_independent"].update(separate_scope_report(source, settings["clusters"], budgets))
        return report

    def render(report):
        text = original["render"](report)
        info = report["budget_independent"]
        return text + "\n" + "\n".join(render_separate(info)) if "separately_reported" in info else text

    try:
        base.MODELS, base.load_model_source, base.build_report, base.render = MODELS, load_model_source, build_report, render
        yield
    finally:
        for name, value in original.items():
            setattr(base, name, value)


def main(project_root, argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if requested_model(argv) not in INVENTORIES:
        return base.main(project_root, argv)
    with inventory_models():
        return base.main(project_root, argv)
