"""Step 15d Task 4a and the one-table collection (hpc/07_collect_controls.py). Standard library only.

Margins (Task 4a). Every SST-2 run writes margins_<set>.json with the per-example margin
m = logp(" positive") - logp(" negative") in input order, the prediction (m > 0) and the label: clean in
clean/ (02), grid tasks in faults/<task>/ (03b), controls in controls/<name>/ (05). Against clean, per set:
  mean_margin_shift            mean(m_faulty - m_clean)
  mean_abs_margin_shift        mean |m_faulty - m_clean|
  mean_shift_toward_label      mean((m_faulty - m_clean) * s), s = +1 for a positive label, -1 for a negative one;
                               negative = the model moved away from the correct answer
  flips_right_to_wrong         clean correct -> faulty wrong;  flips_wrong_to_right the reverse
  prediction_changes           both directions
A run whose margins files are missing is listed under "missing_margins" (it needs a rerun of its stage).
"""

import csv
import json
from pathlib import Path
import statistics

from fault_lora.evaluation import inkling2_hpc_tasks as T

CLEAN_DIR, FAULTS_DIR, CONTROLS_DIR, PPL_DIR, WEIGHT_STATS_DIR, SUMMARY_DIR = "clean", "faults", "controls", "ppl", "weight_stats", "summary"
REACH_FILE = "reach.json"            # 03c (and 03b results carry the same record under "reach")
CONTROL_NAMES = ("adjacent-p0.5-all-seed0", "adjacent-p1-all-seed0", "control-random-codes-all-seed0", "control-zero-codes-all-seed0")


def margins_file(directory, name):
    return Path(directory) / f"margins_{name}.json"


def read_margins(directory, name):
    path = margins_file(directory, name)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if not (len(value["margins"]) == len(value["predictions"]) == len(value["labels"])):
        raise ValueError(f"{path}: margins, predictions and labels differ in length")
    return value


def compare_margins(clean, faulty):
    if clean["labels"] != faulty["labels"]:
        raise ValueError("Clean and faulty margins are for different examples (labels differ)")
    n = len(clean["labels"])
    shifts = [f - c for c, f in zip(clean["margins"], faulty["margins"])]
    sign = [1 if y == 1 else -1 for y in clean["labels"]]
    right_c = [p == y for p, y in zip(clean["predictions"], clean["labels"])]
    right_f = [p == y for p, y in zip(faulty["predictions"], faulty["labels"])]
    return {"examples": n, "mean_margin_shift": sum(shifts) / n, "mean_abs_margin_shift": sum(abs(s) for s in shifts) / n,
            "max_abs_margin_shift": max(abs(s) for s in shifts),
            "mean_shift_toward_label": sum(s * g for s, g in zip(shifts, sign)) / n,
            "flips_right_to_wrong": sum(c and not f for c, f in zip(right_c, right_f)),
            "flips_wrong_to_right": sum(f and not c for c, f in zip(right_c, right_f)),
            "prediction_changes": sum(a != b for a, b in zip(clean["predictions"], faulty["predictions"])),
            "accuracy_clean": sum(right_c) / n, "accuracy_faulty": sum(right_f) / n}


def margin_report(base, directory):
    """{set: comparison} for one run directory, or None per set whose margins are missing."""
    out = {}
    for name in T.TEST_SETS:
        clean, faulty = read_margins(Path(base) / CLEAN_DIR, name), read_margins(directory, name)
        out[name] = None if clean is None or faulty is None else compare_margins(clean, faulty)
    return out


def _json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _sd(values):
    values = [v for v in values if v is not None]
    return statistics.stdev(values) if len(values) > 1 else None


def _reach_summary(reach):
    if not reach:
        return None
    return {"differing_elements": reach["differing_elements"], "expected_value_changes": reach["expected_value_changes"],
            "all_tensors_match": bool(reach["all_tensors_match"] and reach.get("passed", False)),
            "relative_frobenius_error": reach["overall"]["relative_frobenius_error"],
            "max_abs_logit_diff": (reach.get("probe") or {}).get("max_abs_logit_diff")}


def grid_rows(base):
    """One row per 03b setting: SST-2 accuracies (mean over patterns), Task 1 (03c reach.json or 03b's own), margins."""
    base = Path(base)
    by_setting, missing = {}, []
    for t in T.task_grid():
        name = T.task_name(t)
        directory = base / FAULTS_DIR / name
        result = _json(directory / T.RESULT_FILE)
        if result is None:
            continue
        reach = _json(directory / REACH_FILE) or result.get("reach")
        margins = margin_report(base, directory)
        if any(v is None for v in margins.values()):
            missing.append(name)
        by_setting.setdefault(T.setting_label(t), []).append({"task": name, "seed": t["seed"], "result": result, "reach": _reach_summary(reach),
                                                              "margins": margins, "t": t})
    rows = []
    for label, runs in by_setting.items():
        t = runs[0]["t"]
        row = {"setting": label, "kind": "grid", "mode": t["mode"], "value": t["setting"], "region": t["region"], "runs": len(runs),
               "seeds": sorted(r["seed"] for r in runs)}
        for name in T.TEST_SETS:
            accs = [r["result"]["accuracy"][name] for r in runs]
            row[f"acc_{name}"], row[f"acc_{name}_sd"] = _mean(accs), _sd(accs)
            for k in ("flips_right_to_wrong", "flips_wrong_to_right", "mean_margin_shift", "mean_shift_toward_label", "mean_abs_margin_shift"):
                row[f"{k}_{name}"] = _mean([r["margins"][name][k] if r["margins"][name] else None for r in runs])
        reached = [r["reach"] for r in runs if r["reach"]]
        row["reach_runs"] = len(reached)
        row["reach_all_match"] = all(r["all_tensors_match"] for r in reached) if reached else None
        row["differing_elements"] = _mean([r["differing_elements"] for r in reached])
        row["expected_value_changes"] = _mean([r["expected_value_changes"] for r in reached])
        row["relative_frobenius_error"] = _mean([r["relative_frobenius_error"] for r in reached])
        row["max_abs_logit_diff"] = _mean([r["max_abs_logit_diff"] for r in reached])
        row["faults"] = _mean([r["result"]["pattern_totals"]["faults"] for r in runs])
        rows.append(row)
    return rows, missing


def control_rows(base):
    base = Path(base)
    rows, missing = [], []
    for name in CONTROL_NAMES:
        directory = base / CONTROLS_DIR / name
        result = _json(directory / T.RESULT_FILE)
        if result is None:
            continue
        margins = margin_report(base, directory)
        if any(v is None for v in margins.values()):
            missing.append(name)
        reach = _reach_summary(result.get("reach"))
        row = {"setting": name, "kind": "control", "runs": 1, "seeds": [result["task"]["seed"]]}
        for set_name in T.TEST_SETS:
            row[f"acc_{set_name}"] = result["accuracy"][set_name]
            for k in ("flips_right_to_wrong", "flips_wrong_to_right", "mean_margin_shift", "mean_shift_toward_label", "mean_abs_margin_shift"):
                row[f"{k}_{set_name}"] = margins[set_name][k] if margins[set_name] else None
        row.update({"reach_runs": 1 if reach else 0, "reach_all_match": reach["all_tensors_match"] if reach else None,
                    "differing_elements": reach["differing_elements"] if reach else None,
                    "expected_value_changes": reach["expected_value_changes"] if reach else None,
                    "relative_frobenius_error": reach["relative_frobenius_error"] if reach else None,
                    "max_abs_logit_diff": reach["max_abs_logit_diff"] if reach else None,
                    "faults": (result.get("pattern_totals") or {}).get("faults")})
        rows.append(row)
    return rows, missing


def ppl_results(base):
    out = {}
    for path in sorted((Path(base) / PPL_DIR).glob(f"*/{T.RESULT_FILE}")):
        value = json.loads(path.read_text())
        out[path.parent.name] = value
    return out


def table_rows(results_root):
    base = Path(results_root) / "inkling2"
    clean = _json(base / CLEAN_DIR / "clean_eval.json")
    grid, missing_grid = grid_rows(base)
    controls, missing_controls = control_rows(base)
    ppl = ppl_results(base)
    rows = []
    if clean:
        row = {"setting": "clean", "kind": "clean", "runs": 1, "differing_elements": 0, "relative_frobenius_error": 0.0}
        for name in T.TEST_SETS:
            row[f"acc_{name}"] = clean["accuracy"][name]
        rows.append(row)
    rows += grid + controls
    ppl_by_setting = {}
    for name, value in ppl.items():
        ppl_by_setting[name] = value
    for row in rows:
        key = "clean" if row["kind"] == "clean" else (f"{row['setting']}-seed0" if row["kind"] == "grid" else row["setting"])
        value = ppl_by_setting.get(key)
        if value:
            row["ppl_wikitext2"] = value["perplexity"]["perplexity"]
            row["hidden_cosine_mean"] = value["probe"]["hidden_cosine_mean"]
            row["hidden_cosine_min"] = value["probe"]["hidden_cosine_min"]
            row["ppl_setting_seed"] = key
            if row["kind"] == "clean":
                row["reach_all_match"] = value["reach"]["all_tensors_match"]
                row["differing_elements"] = value["reach"]["differing_elements"]
    weight = _json(base / WEIGHT_STATS_DIR / "weight_stats.json")
    return {"rows": rows, "missing_margins": missing_grid + missing_controls, "ppl_runs": sorted(ppl), "weight_stats": weight}


def _fmt(value, kind="f", digits=2):
    if value is None:
        return "—"
    if kind == "pct":
        return f"{100 * value:.{digits}f}"
    if kind == "int":
        return f"{value:,.0f}"
    if kind == "e":
        return f"{value:.3g}"
    return f"{value:.{digits}f}"


def format_table(collected):
    v, t = T.TEST_SETS
    header = ("| setting | runs | elements differing (mean) | = expected? | rel. Frobenius error | SST-2 val % | SST-2 test % | "
              "flips val (R→W / W→R) | flips test (R→W / W→R) | margin shift val / test | shift toward label val / test | "
              "WikiText-2 ppl | hidden cos (mean / min) |")
    lines = [header, "|" + "---|" * 13]
    for r in collected["rows"]:
        match = {True: "yes", False: "NO", None: "—"}[r.get("reach_all_match")]
        lines.append("| " + " | ".join([
            r["setting"], str(r.get("runs", "")), _fmt(r.get("differing_elements"), "int"), match, _fmt(r.get("relative_frobenius_error"), "e"),
            _fmt(r.get(f"acc_{v}"), "pct"), _fmt(r.get(f"acc_{t}"), "pct"),
            f"{_fmt(r.get(f'flips_right_to_wrong_{v}'), 'f', 1)} / {_fmt(r.get(f'flips_wrong_to_right_{v}'), 'f', 1)}",
            f"{_fmt(r.get(f'flips_right_to_wrong_{t}'), 'f', 1)} / {_fmt(r.get(f'flips_wrong_to_right_{t}'), 'f', 1)}",
            f"{_fmt(r.get(f'mean_margin_shift_{v}'), 'f', 3)} / {_fmt(r.get(f'mean_margin_shift_{t}'), 'f', 3)}",
            f"{_fmt(r.get(f'mean_shift_toward_label_{v}'), 'f', 3)} / {_fmt(r.get(f'mean_shift_toward_label_{t}'), 'f', 3)}",
            _fmt(r.get("ppl_wikitext2"), "f", 3),
            f"{_fmt(r.get('hidden_cosine_mean'), 'f', 4)} / {_fmt(r.get('hidden_cosine_min'), 'f', 4)}"]) + " |")
    notes = ["Grid rows: means over the patterns found (runs); WikiText-2 and hidden cosine are seed 0 only (06).",
             "elements differing: live expert elements of layers 0-19 != clean decode (03c reach.json, 03b/05/06 'reach').",
             "Margin shift = mean(m_faulty - m_clean), m = logp(' positive') - logp(' negative'); toward label < 0 = damage."]
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"


def write_outputs(results_root, collected, table):
    out = Path(results_root) / "inkling2" / SUMMARY_DIR
    out.mkdir(parents=True, exist_ok=True)
    rows = collected["rows"]
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(out / "controls_table.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()})
    (out / "controls_table.md").write_text(table)
    (out / "controls_table.json").write_text(json.dumps(collected, indent=1) + "\n")
    return out
