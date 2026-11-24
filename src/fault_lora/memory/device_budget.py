"""Step 14a budget table: on-chip budget + model + device -> cells needed, bits per cell that fit, cell fault probability.

Analytic only; reads the saved encodings for weight counts and level use. Per-level
probabilities come from fault_lora.memory.device_models through the Step 13a estimator
(device_level_table / table_level_errors), so there is one source of device numbers.
"""

import argparse
import csv
import json
from pathlib import Path

from fault_lora.memory.fault_rate_estimate import (BITS_PER_CELL, BITS_PER_MB, MEANINGS, average, budget_rows, device_level_table, file_sha256,
                                                   load_model_source, storage_rows, table_level_errors)

MODELS = ("resnet18", "tinybert-linear", "tinybert-linear-emb")


def fault_at(table, source, bits_per_cell):
    """Per-level fault probabilities and their means (saved level use, and equal use) for one b."""
    entry = table["bits_per_cell"].get(str(bits_per_cell))
    if entry is None:
        return None
    errors = table_level_errors(entry, bits_per_cell)
    occupancy = source["occupancy"][str(bits_per_cell)] if source["occupancy"] else None
    return {"bits_per_cell": bits_per_cell, "model": entry["model"], "per_level_fault": errors["fault"], "per_level_down": errors["down"], "per_level_up": errors["up"],
            "mean_fault_level_use": None if occupancy is None else average(occupancy, errors["fault"]),
            "mean_fault_uniform": sum(errors["fault"]) / len(errors["fault"])}


def summarize(models, budgets, conditions, *, device, root, config, force_bits_per_cell=4, meaning="slc-area"):
    rows, sources = [], {}
    for model in models:
        source = sources[model] = load_model_source(model, config, root, clusters=config["clusters"])
        storage = storage_rows(source["num_weights"], config["clusters"])
        for condition in conditions:
            table = device_level_table(device, **condition)
            for budget in budgets:
                fits = budget_rows(storage, budget)
                chosen = next(r for r in fits if r["budget_meaning"] == meaning)["fewest_levels_that_fit"]
                fitting = {m: [r["bits_per_cell"] for r in fits if r["budget_meaning"] == m and r["fits"]] for m in MEANINGS}
                rows.append({"model": model, "num_weights": source["num_weights"], "device": device, **condition, "budget_mb": budget,
                             "cells_needed": {str(item["bits_per_cell"]): item["cells_needed"] for item in storage},
                             "bits_per_cell_that_fit": fitting, "budget_meaning": meaning, "fewest_bits_per_cell_that_fit": chosen,
                             "at_fewest": None if chosen is None else fault_at(table, source, chosen),
                             "forced_bits_per_cell": force_bits_per_cell, "forced_fits": force_bits_per_cell in fitting[meaning],
                             "at_forced": fault_at(table, source, force_bits_per_cell)})
    return rows, sources


def fmt(value):
    return "—" if value is None else ("0" if value == 0 else (f"{100 * value:.3g}%" if value >= 1e-4 else f"{value:.1e}"))


def render(rows):
    lines = ["| Model | Read noise (uA) | Budget (MB) | Cells needed at b = 1 / 2 / 3 / 4 | b that fit (slc-area) | Fewest b: mean fault (level use) | "
             "b = 4 forced: L0 / L1 / interior / L15 | b = 4 forced: mean (level use) | b = 4 forced: mean (equal use) |",
             "| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |"]
    for r in rows:
        cells = " / ".join(f"{r['cells_needed'][str(b)]:,}" for b in BITS_PER_CELL)
        forced = r["at_forced"]
        per = forced["per_level_fault"]
        lines.append(f"| {r['model']} | {r['read_noise_ua']:g} | {r['budget_mb']:g} | {cells} | {', '.join(map(str, r['bits_per_cell_that_fit'][r['budget_meaning']])) or 'none'} "
                     f"| b = {r['fewest_bits_per_cell_that_fit']}: {fmt(r['at_fewest']['mean_fault_level_use']) if r['at_fewest'] else '—'} "
                     f"| {fmt(per[0])} / {fmt(per[1])} / {fmt(per[len(per) // 2])} / {fmt(per[-1])} | {fmt(forced['mean_fault_level_use'])} | {fmt(forced['mean_fault_uniform'])} |")
    return "\n".join(lines)


def main(project_root, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fault_rate_estimate.json")
    parser.add_argument("--budget-mb", type=float, nargs="+", default=[128.0], help="One or more budgets in MB (1 MB = 2^20 bytes).")
    parser.add_argument("--model", choices=MODELS, nargs="+", default=["resnet18"])
    parser.add_argument("--device", default="ctt_maxnvm2019", choices=("ctt_maxnvm2019", "ctt_dac2018", "rram_msxfi", "fefet_msxfi"))
    parser.add_argument("--read-noise-ua", type=float, nargs="+", default=[0.0], help="CTT only; one condition per value.")
    parser.add_argument("--l0-gap-ua", type=float, default=None)
    parser.add_argument("--sigma-prog-ua", type=float, default=None)
    parser.add_argument("--sigma-mode", choices=("flat", "interpolated"), default="flat")
    parser.add_argument("--force-bits-per-cell", type=int, choices=BITS_PER_CELL, default=4)
    parser.add_argument("--budget-meaning", choices=MEANINGS, default="slc-area")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    root = Path(project_root)
    config = json.loads((root / args.config).read_text())
    conditions = [{"read_noise_ua": noise, "l0_gap_ua": args.l0_gap_ua, "sigma_prog_ua": args.sigma_prog_ua, "sigma_mode": args.sigma_mode} for noise in args.read_noise_ua]
    results = root / config.get("results_root", "results") / args.run_id
    if results.exists():
        raise FileExistsError(f"{results} exists; choose a new --run-id")
    rows, sources = summarize(args.model, args.budget_mb, conditions, device=args.device, root=root, config=config,
                              force_bits_per_cell=args.force_bits_per_cell, meaning=args.budget_meaning)
    results.mkdir(parents=True)
    (results / "summary.json").write_text(json.dumps({"inputs": {"cli": vars(args), "config": config, "mb_definition": "1 MB = 2^20 bytes",
                                                                 "encodings": {m: s["encoding"] for m, s in sources.items()},
                                                                 "source_sha256": {p: file_sha256(root / p) for p in ("src/fault_lora/memory/device_budget.py",
                                                                                                                         "src/fault_lora/memory/fault_rate_estimate.py",
                                                                                                                         "src/fault_lora/memory/device_models.py")}},
                                                      "rows": rows}, indent=2) + "\n")
    with open(results / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "read_noise_ua", "budget_mb", *[f"cells_b{b}" for b in BITS_PER_CELL], "bits_per_cell_that_fit", "fewest_b", "fewest_b_mean_fault_level_use",
                         "forced_b", "forced_fits", "forced_mean_fault_level_use", "forced_mean_fault_uniform", *[f"forced_level{l}_fault" for l in range(2 ** args.force_bits_per_cell)]])
        for r in rows:
            writer.writerow([r["model"], r["read_noise_ua"], r["budget_mb"], *[r["cells_needed"][str(b)] for b in BITS_PER_CELL],
                             " ".join(map(str, r["bits_per_cell_that_fit"][r["budget_meaning"]])), r["fewest_bits_per_cell_that_fit"],
                             r["at_fewest"]["mean_fault_level_use"] if r["at_fewest"] else None, r["forced_bits_per_cell"], r["forced_fits"],
                             r["at_forced"]["mean_fault_level_use"], r["at_forced"]["mean_fault_uniform"], *r["at_forced"]["per_level_fault"]])
    text = render(rows)
    (results / "summary.md").write_text(text + "\n")
    print(text)
    shown = results.relative_to(root) if results.resolve().is_relative_to(root.resolve()) else results
    print(f"\nWrote {shown}/summary.json, summary.csv, summary.md")
    return rows
