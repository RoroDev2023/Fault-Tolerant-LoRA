"""Step 15c: the Slurm array grid for Inkling 2 Mini fault runs, and collection of their outputs.

Standard library only (hpc/04_collect.py runs it without torch).

Grid, in array-index order:
  adjacent  p in ADJACENT_PROBABILITIES, region all,               pattern seeds 0-4   (25 tasks)
  device    read noise in READ_NOISE_UA (CTT), region all,         pattern seeds 0-4   (20 tasks)
  ablation  adjacent p = 0.05, regions looped and nonlooped,       pattern seeds 0-4   (10 tasks)
A record's faults depend only on (pattern seed, record name), so the looped and nonlooped patterns of
seed s are exactly the looped / nonlooped parts of the region-all p = 0.05 pattern of seed s.
"""

import csv
import json
import math
from pathlib import Path
import statistics

ADJACENT_PROBABILITIES = (0.0009, 0.01, 0.05, 0.10, 0.20)
READ_NOISE_UA = (0.0, 0.92, 1.29, 1.76)
ABLATION_PROBABILITY = 0.05
ABLATION_REGIONS = ("looped", "nonlooped")
PATTERN_SEEDS = (0, 1, 2, 3, 4)
DEVICE = "ctt_maxnvm2019"
TEST_SETS = ("sst2-validation-872", "sst2-original-test-1820")
RESULT_FILE = "result.json"
PATTERNS_DIR = "patterns"                     # 03a output: patterns/<task name>/record.json (inkling2_hpc_patterns)
PATTERN_RECORD_FILE = "record.json"
SPLIT_PIPELINE = "03a+03b"


def task_grid():
    tasks = []
    for p in ADJACENT_PROBABILITIES:
        tasks += [{"mode": "adjacent", "setting": p, "region": "all", "seed": s} for s in PATTERN_SEEDS]
    for noise in READ_NOISE_UA:
        tasks += [{"mode": "device", "setting": noise, "region": "all", "seed": s} for s in PATTERN_SEEDS]
    for region in ABLATION_REGIONS:
        tasks += [{"mode": "adjacent", "setting": ABLATION_PROBABILITY, "region": region, "seed": s} for s in PATTERN_SEEDS]
    return tasks


def task(index):
    tasks = task_grid()
    if not 0 <= index < len(tasks):
        raise IndexError(f"Array index {index} outside 0-{len(tasks) - 1}")
    return dict(tasks[index], index=index)


def setting_label(t):
    value = f"p{t['setting']:g}" if t["mode"] == "adjacent" else f"rn{t['setting']:g}ua"
    return f"{t['mode']}-{value}-{t['region']}"


def task_name(t):
    return f"{setting_label(t)}-seed{t['seed']}"


def setting_key(t):
    return (t["mode"], float(t["setting"]), t["region"])


class IncompleteSettings(ValueError):
    pass


def read_results(faults_dir):
    """All task results under faults_dir/<task name>/result.json, checked against the grid."""
    expected = {task_name(t): t for t in task_grid()}
    results = []
    for path in sorted(Path(faults_dir).glob(f"*/{RESULT_FILE}")):
        result = json.loads(path.read_text())
        t = result["task"]
        name = task_name(t)
        if name != path.parent.name or name not in expected:
            raise ValueError(f"{path}: task {t} does not match the grid entry for this directory")
        for key in ("mode", "region", "seed"):
            if t[key] != expected[name][key]:
                raise ValueError(f"{path}: task {key} differs from the grid")
        results.append(result)
    return results


def summarize(results, clean=None, *, partial=False):
    """Mean and sample SD (n - 1) over the 5 patterns of each setting, per test set.

    A setting with missing (or duplicate) patterns is refused: IncompleteSettings is raised, unless
    ``partial``, in which case it is reported as incomplete with no numbers.
    """
    by_setting = {}
    for result in results:
        by_setting.setdefault(setting_key(result["task"]), []).append(result)
    rows, problems = [], []
    for t in task_grid():
        key = setting_key(t)
        if t["seed"] != PATTERN_SEEDS[0]:
            continue
        found = by_setting.get(key, [])
        seeds = sorted(r["task"]["seed"] for r in found)
        row = {"mode": t["mode"], "setting": t["setting"], "region": t["region"], "label": setting_label(t),
               "patterns": len(found), "seeds": seeds}
        if seeds != list(PATTERN_SEEDS):
            missing = sorted(set(PATTERN_SEEDS) - set(seeds))
            duplicate = sorted({s for s in seeds if seeds.count(s) > 1})
            problems.append(f"{setting_label(t)}: missing seeds {missing}" + (f", duplicate seeds {duplicate}" if duplicate else ""))
            row["status"] = "incomplete"
            rows.append(row)
            continue
        row["status"] = "complete"
        for name in TEST_SETS:
            values = [r["accuracy"][name] for r in sorted(found, key=lambda r: r["task"]["seed"])]
            row[f"{name}_mean"] = statistics.fmean(values)
            row[f"{name}_sd"] = statistics.stdev(values)
            row[f"{name}_values"] = values
        for field in ("realized_fault_rate", "zero_sign_flips", "faults"):
            row[f"{field}_mean"] = statistics.fmean(r["pattern_totals"][field] for r in found)
        row["mean_abs_change_per_fault_mean"] = statistics.fmean(r["fault_change"]["all"]["mean_abs_change_per_fault"] for r in found)
        rows.append(row)
    if problems and not partial:
        raise IncompleteSettings("Refusing to summarize settings with missing patterns:\n  " + "\n  ".join(problems))
    return {"clean": clean, "settings": rows, "incomplete": problems}


def task_rows(results):
    rows = []
    for r in sorted(results, key=lambda r: r["task"]["index"]):
        t = r["task"]
        row = {"index": t["index"], "name": task_name(t), "mode": t["mode"], "setting": t["setting"], "region": t["region"],
               "seed": t["seed"], "pipeline": r.get("pipeline", "03 (deprecated single job)"), "prompt_format": r["prompt_format"]}
        for name in TEST_SETS:
            row[f"acc_{name}"] = r["accuracy"][name]
        totals = r["pattern_totals"]
        row.update({"cells": totals["cells"], "faults": totals["faults"], "realized_fault_rate": totals["realized_fault_rate"],
                    "value_changes": totals["value_changes"], "zero_sign_flips": totals["zero_sign_flips"],
                    "pattern_digest": r["pattern_digest"], "audit_passed": r["audit_passed"]})
        for region, stats in r["fault_change"].items():
            row[f"mean_abs_change_{region}"] = stats["mean_abs_change_per_fault"]
            row[f"faults_{region}"] = stats["faults"]
            row[f"zero_sign_flips_{region}"] = stats["zero_sign_flips"]
        rows.append(row)
    return rows


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()})


def format_table(summary):
    def pct(mean, sd=None):
        return f"{100 * mean:.2f}" + ("" if sd is None else f" ± {100 * sd:.2f}")

    lines = ["| setting | region | patterns | " + " | ".join(f"{n} acc % (mean ± SD)" for n in TEST_SETS) + " |",
             "|---|---|---:|" + "---:|" * len(TEST_SETS)]
    clean = summary.get("clean")
    if clean:
        lines.append(f"| clean ({clean['prompt_format']} prompt) | — | — | " + " | ".join(pct(clean["accuracy"][n]) for n in TEST_SETS) + " |")
    for row in summary["settings"]:
        setting = f"adjacent p = {row['setting']:g}" if row["mode"] == "adjacent" else f"CTT read noise {row['setting']:g} µA"
        if row["status"] != "complete":
            cells = " | ".join("incomplete" for _ in TEST_SETS)
        else:
            cells = " | ".join(pct(row[f"{n}_mean"], row[f"{n}_sd"]) for n in TEST_SETS)
        lines.append(f"| {setting} | {row['region']} | {row['patterns']}/{len(PATTERN_SEEDS)} | {cells} |")
    return "\n".join(lines) + "\n"


def pattern_records(base):
    """Names of the 03a tasks whose record.json exists under base/patterns."""
    return sorted(path.parent.name for path in Path(base, PATTERNS_DIR).glob(f"*/{PATTERN_RECORD_FILE}"))


def check_pattern_records(base, results):
    """Every 03b result must still match its 03a record (pattern digest, passed audit)."""
    for result in results:
        if result.get("pipeline") != SPLIT_PIPELINE:
            continue
        path = Path(base) / PATTERNS_DIR / task_name(result["task"]) / PATTERN_RECORD_FILE
        if not path.exists():
            raise ValueError(f"{path} missing, but {task_name(result['task'])} was evaluated from it (03b)")
        record = json.loads(path.read_text())
        if record.get("pattern_digest") != result["pattern_digest"] or record.get("audit_passed") is not True:
            raise ValueError(f"{path}: pattern digest or audit differs from the 03b result of {task_name(result['task'])}")


def collect(results_root, *, partial=False):
    """Merge results_root/inkling2/faults/*/result.json into tasks.csv, summary.csv/json/md under results_root/inkling2/summary.

    Results of the split pipeline (03a + 03b) are checked against their patterns/<task>/record.json.
    """
    base = Path(results_root) / "inkling2"
    results = read_results(base / "faults")
    check_pattern_records(base, results)
    clean_path = base / "clean" / "clean_eval.json"
    clean = json.loads(clean_path.read_text()) if clean_path.exists() else None
    out = base / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = task_rows(results)
    write_csv(out / "tasks.csv", rows)
    summary = summarize(results, clean, partial=partial)
    write_csv(out / "summary.csv", [{k: v for k, v in r.items()} for r in summary["settings"]])
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    table = format_table(summary)
    (out / "summary.md").write_text(table)
    return summary, table, len(rows)


def array_spec():
    return f"0-{len(task_grid()) - 1}"


assert len({task_name(t) for t in task_grid()}) == len(task_grid())
assert not any(math.isnan(t["setting"]) for t in task_grid())
