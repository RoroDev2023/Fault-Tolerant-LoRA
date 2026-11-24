"""Step 14b analysis: how much LoRA adds on top of BatchNorm recalibration at each CTT condition (reads saved runs only).

Arms per CTT condition, on the same saved Step 14a patterns (sorted mapping):
no repair and BN recalibration (Step 14a, reused), LoRA on the faulty base, and
LoRA on the BN-recalibrated faulty base (Step 14b). Control: LoRA on the
fault-free retrained base (Step 11c runs, identical recipe). Transfer: a trained
adapter evaluated on the other saved patterns of its condition, no training.
Test sets are never pooled.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from fault_lora.evaluation.clustered_baseline import sha256_file, write_json
from fault_lora.evaluation.fault_checks import require
from fault_lora.evaluation.fault_sweep import summarize_values
from fault_lora.evaluation.source_hashes import compare_source_hashes, unique_changes

SPLITS = ("test", "validation")
ARMS = ("no_repair", "bn_recalibration", "lora", "bn_lora")
ARM_LABELS = {"no_repair": "No repair", "bn_recalibration": "BN recalibration", "lora": "LoRA", "bn_lora": "BN recalibration + LoRA"}
KIND_ARM = {"device-faulty": "lora", "device-bn-faulty": "bn_lora"}
RECIPE = ("target_names", "epochs", "batch_size", "evaluation_batch_size", "learning_rate", "weight_decay", "max_grad_norm", "device")


@dataclass
class DeviceLoraControlsConfig:
    run_id: str = "resnet18-cifar10-lora14b-controls"
    matrix_config: str = "configs/resnet18_cifar10_lora14b_matrix.json"
    step14a_results: str = "results/resnet18-cifar10-ctt-faults-seed1400"
    conditions: list = field(default_factory=lambda: ["ctt-rn0p92", "ctt-rn1p29", "ctt-rn1p76"])
    reference_condition: str = "ctt-cell"
    pattern_seeds: list = field(default_factory=lambda: [1400, 1401, 1402])
    training_seeds: list = field(default_factory=lambda: [42, 43])
    control_runs: list = field(default_factory=lambda: [f"resnet18-cifar10-lora-retrained-clustered-none-r4-train{seed}" for seed in (42, 43)])
    results_root: str = "results"

    def validate(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.run_id):
            raise ValueError("run_id must be a simple directory name")
        if not self.conditions or len(set(self.conditions)) != len(self.conditions) or self.reference_condition in self.conditions:
            raise ValueError("conditions must be distinct and exclude the reference condition")
        if len(self.control_runs) != len(self.training_seeds):
            raise ValueError("One control run per training seed")


def pattern_id(condition, seed):
    return f"{condition}-sorted-seed{seed}"


def load_inputs(root, config):
    from fault_lora.training.device_recovery_matrix import DeviceRecoveryMatrixConfig, verify_device_matrix

    matrix = DeviceRecoveryMatrixConfig(**json.loads((root / config.matrix_config).read_text()))
    matrix_dir = root / matrix.results_root / matrix.matrix_id
    require(json.loads((matrix_dir / "status.json").read_text())["status"] == "complete", "Step 14b matrix is incomplete")
    verification = verify_device_matrix(root, matrix)
    require(verification["status"] == "passed", "Step 14b matrix does not verify")
    step14a = root / config.step14a_results
    require(json.loads((step14a / "verification.json").read_text())["status"] == "passed", "Step 14a run is not verified")
    records = {r["record_id"]: r for r in json.loads((step14a / "measurements.json").read_text())}
    reference = json.loads((step14a / "reference.json").read_text())
    runs = {}
    for row in json.loads((matrix_dir / "summary.json").read_text()):
        metrics = json.loads((root / matrix.results_root / row["run_id"] / "metrics.json").read_text())
        runs[(KIND_ARM[metrics["base_kind"]], metrics["pattern_id"], metrics["config"]["seed"])] = metrics
    transfers = json.loads((matrix_dir / "transfers.json").read_text())
    controls = {}
    for seed, run_id in zip(config.training_seeds, config.control_runs):
        directory = root / config.results_root / run_id
        require(json.loads((directory / "status.json").read_text())["status"] == "complete", f"Control run incomplete: {run_id}")
        metrics = json.loads((directory / "metrics.json").read_text())
        require(metrics["base_kind"] == "retrained-clustered" and metrics["config"]["seed"] == seed and metrics["config"]["rank"] == 4 and metrics["config"]["alpha"] == 4.0,
                f"Control run is not the declared fault-free LoRA run: {run_id}")
        require(all(metrics["config"][name] == getattr(matrix, name) for name in RECIPE), f"Control recipe differs from Step 14b: {run_id}")
        require(sha256_file(root / metrics["best_checkpoint"]) == metrics["best_checkpoint_sha256"], f"Control adapter changed: {run_id}")
        compare_source_hashes(root, json.loads((directory / "source_sha256.json").read_text()), f"Control run source changed: {run_id}")
        controls[seed] = metrics
    inputs = [matrix_dir / name for name in ("summary.json", "transfers.json", "verification.json")] + [step14a / name for name in ("measurements.json", "reference.json")] \
        + [root / config.results_root / run_id / "metrics.json" for run_id in config.control_runs]
    return {"matrix": matrix, "verification": verification, "records": records, "reference": reference, "runs": runs, "transfers": transfers, "controls": controls,
            "input_sha256": {str(path.relative_to(root)): sha256_file(path) for path in inputs}}


def stats(values):
    return summarize_values(values) if values else None


def paired(values):
    """Mean, SD, range, and how many pairs are positive / negative."""
    if not values:
        return None
    return {**summarize_values(values), "pairs": values, "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values), "n": len(values)}


def analyze(data, config):
    records, runs, controls = data["records"], data["runs"], data["controls"]
    result = {"run_id": config.run_id, "conditions": {}, "reference": {}, "controls": {}}
    for split in SPLITS:
        control = [controls[s]["after"][split]["accuracy"] for s in config.training_seeds]
        result["controls"][split] = {"fault_free_no_repair": data["reference"]["no_repair"][split]["accuracy"],
                                     "fault_free_bn_recalibrated": data["reference"]["bn_recalibrated"][split]["accuracy"],
                                     "lora_fault_free": stats(control), "lora_fault_free_per_seed": dict(zip(map(str, config.training_seeds), control))}
        reference = [records[pattern_id(config.reference_condition, p)] for p in config.pattern_seeds]
        result["reference"][split] = {"condition": config.reference_condition, "realized_fault_rate": stats([r["counts"]["realized_fault_rate"] for r in reference]),
                                      "no_repair": stats([r["no_repair"][split]["accuracy"] for r in reference]),
                                      "bn_recalibration": stats([r["bn_recalibrated"][split]["accuracy"] for r in reference])}
    for condition in config.conditions:
        entry = {"realized_fault_rate": stats([records[pattern_id(condition, p)]["counts"]["realized_fault_rate"] for p in config.pattern_seeds]), "splits": {}}
        for split in SPLITS:
            base = {arm: {p: records[pattern_id(condition, p)][key][split]["accuracy"] for p in config.pattern_seeds}
                    for arm, key in (("no_repair", "no_repair"), ("bn_recalibration", "bn_recalibrated"))}
            trained = {arm: {(p, s): runs[(arm, pattern_id(condition, p), s)]["after"][split]["accuracy"] for p in config.pattern_seeds for s in config.training_seeds}
                       for arm in ("lora", "bn_lora")}
            for arm in ("lora", "bn_lora"):
                for (p, s), metrics in ((key, runs[(arm, pattern_id(condition, key[0]), key[1])]) for key in trained[arm]):
                    before = base["bn_recalibration" if arm == "bn_lora" else "no_repair"][p]
                    require(metrics["before"][split]["accuracy"] == before, f"Run base differs from Step 14a: {metrics['run_id']}")
            control = {s: controls[s]["after"][split]["accuracy"] for s in config.training_seeds}
            arms = {arm: stats(list(base[arm].values())) for arm in base} | {arm: stats(list(trained[arm].values())) for arm in trained}
            differences = {
                "lora_minus_bn": paired([100 * (v - base["bn_recalibration"][p]) for (p, s), v in trained["lora"].items()]),
                "bn_lora_minus_bn": paired([100 * (v - base["bn_recalibration"][p]) for (p, s), v in trained["bn_lora"].items()]),
                "bn_lora_minus_lora": paired([100 * (trained["bn_lora"][k] - trained["lora"][k]) for k in trained["lora"]]),
                "bn_minus_no_repair": paired([100 * (base["bn_recalibration"][p] - base["no_repair"][p]) for p in config.pattern_seeds]),
                "lora_damage_left": paired([100 * (v - control[s]) for (p, s), v in trained["lora"].items()]),
                "bn_lora_damage_left": paired([100 * (v - control[s]) for (p, s), v in trained["bn_lora"].items()]),
            }
            transfer = {}
            for arm, kind in (("lora", "device-faulty"), ("bn_lora", "device-bn-faulty")):
                items = [t for t in data["transfers"] if t["condition"] == condition and t["base_kind"] == kind and t["pattern_id"] in {pattern_id(condition, p) for p in config.pattern_seeds}]
                seeds_of = {pattern_id(condition, p): p for p in config.pattern_seeds}
                with_adapter = [t["result"]["with_adapter"][split]["accuracy"] for t in items]
                own_base = [t["result"]["without_adapter"][split]["accuracy"] for t in items]
                for t, value in zip(items, own_base):
                    require(value == base["bn_recalibration" if arm == "bn_lora" else "no_repair"][seeds_of[t["pattern_id"]]], "Transfer base differs from Step 14a")
                trained_on_target = [sum(trained[arm][(seeds_of[t["pattern_id"]], s)] for s in config.training_seeds) / len(config.training_seeds) for t in items]
                transfer[arm] = {"num_evaluations": len(items), "accuracy": stats(with_adapter),
                                 "gain_over_its_base": paired([100 * (a - b) for a, b in zip(with_adapter, own_base)]),
                                 "minus_bn_recalibration": paired([100 * (a - base["bn_recalibration"][seeds_of[t["pattern_id"]]]) for a, t in zip(with_adapter, items)]),
                                 "transfer_gap": paired([100 * (target - a) for target, a in zip(trained_on_target, with_adapter)])}
            entry["splits"][split] = {"arms": arms, "differences": differences, "transfer": transfer}
        result["conditions"][condition] = entry
    result["definitions"] = {
        "pairing": "LoRA arms pair each trained run (pattern, training seed) with BN recalibration of the same pattern; BN+LoRA minus LoRA pairs pattern and seed; damage left pairs the training seed with the fault-free LoRA control.",
        "sign_agreement": "positive / negative = number of pairs above / below zero out of n.",
        "transfer_gap": "Mean accuracy of the same arm trained on the target pattern (over training seeds) minus the transferred adapter's accuracy on that pattern.",
        "variability": "Sample SD (ddof=1) over patterns (base arms) or pattern x seed (trained arms); not a confidence interval."}
    return result


TABLE_FIELDS = ["split", "condition", "arm", "mean", "sample_std", "min", "max", "n"]


def table_rows(result):
    rows = []
    for split in SPLITS:
        for condition, entry in result["conditions"].items():
            for arm, value in entry["splits"][split]["arms"].items():
                rows.append({"split": split, "condition": condition, "arm": arm, "mean": value["mean"], "sample_std": value["sample_std"], "min": value["min"], "max": value["max"],
                             "n": len(entry["splits"][split]["differences"]["bn_minus_no_repair"]["pairs"]) if arm in ("no_repair", "bn_recalibration") else
                             len(entry["splits"][split]["differences"]["lora_minus_bn"]["pairs"])})
    return [{k: str(v) for k, v in row.items()} for row in rows]


COLORS = {"no_repair": "#eb6834", "bn_recalibration": "#eda100", "lora": "#2a78d6", "bn_lora": "#1baf7a"}
MARKERS = {"no_repair": "o", "bn_recalibration": "s", "lora": "D", "bn_lora": "^"}
LABELS = {"ctt-rn0p92": "+0.92 µA", "ctt-rn1p29": "+1.29 µA", "ctt-rn1p76": "+1.76 µA"}


def plot(result, output_dir, split="test"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = list(result["conditions"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
    offsets = {arm: (i - 1.5) * 0.1 for i, arm in enumerate(ARMS)}
    for arm in ARMS:
        values = [result["conditions"][c]["splits"][split]["arms"][arm] for c in conditions]
        left.errorbar([i + offsets[arm] for i in range(len(conditions))], [100 * v["mean"] for v in values], yerr=[100 * (v["sample_std"] or 0) for v in values],
                      color=COLORS[arm], marker=MARKERS[arm], markersize=8, linewidth=2, capsize=3, label=ARM_LABELS[arm])
        if arm in ("lora", "bn_lora"):
            transfer = [result["conditions"][c]["splits"][split]["transfer"][arm]["accuracy"] for c in conditions]
            left.errorbar([i + offsets[arm] + 0.04 for i in range(len(conditions))], [100 * v["mean"] for v in transfer], yerr=[100 * (v["sample_std"] or 0) for v in transfer],
                          color=COLORS[arm], marker=MARKERS[arm], markerfacecolor="white", markersize=8, linewidth=1.5, linestyle="--", capsize=3,
                          label=f"{ARM_LABELS[arm]}, adapter from another pattern")
    controls = result["controls"][split]
    left.axhline(100 * controls["lora_fault_free"]["mean"], color="#2a78d6", linestyle=":", linewidth=1.3, label=f"LoRA on the fault-free base: {100 * controls['lora_fault_free']['mean']:.2f}%")
    left.axhline(100 * controls["fault_free_no_repair"], color="#555555", linestyle=":", linewidth=1.3, label=f"Fault-free, no LoRA: {100 * controls['fault_free_no_repair']:.2f}%")
    left.set_title("Test accuracy by arm (%)", fontsize=12)
    differences = [("lora_minus_bn", "lora", "LoRA − BN recalibration"), ("bn_lora_minus_bn", "bn_lora", "BN recalibration + LoRA − BN recalibration")]
    for i, (key, arm, label) in enumerate(differences):
        values = [result["conditions"][c]["splits"][split]["differences"][key] for c in conditions]
        right.errorbar([j + (i - 0.5) * 0.12 for j in range(len(conditions))], [v["mean"] for v in values], yerr=[v["sample_std"] or 0 for v in values],
                       color=COLORS[arm], marker=MARKERS[arm], markersize=8, linewidth=2, capsize=3, label=label)
        for j, v in enumerate(values):
            right.annotate(f"{v['positive']}/{v['n']} > 0", (j + (i - 0.5) * 0.12, v["mean"]), textcoords="offset points", xytext=(10 if i else -10, -3),
                           ha="left" if i else "right", fontsize=8.5, color="#333333")
    right.axhline(0, color="#555555", linewidth=1)
    right.set_xlim(-0.5, len(conditions) - 0.5)
    right.set_title("Paired gain over BN recalibration (pp)", fontsize=12)
    for axis in (left, right):
        axis.set_xticks(range(len(conditions)))
        axis.set_xticklabels([LABELS.get(c, c) for c in conditions])
        axis.set_xlabel("CTT MaxNVM, 16 levels, read noise (provisional)")
        axis.grid(color="#dddddd", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=8, frameon=False, loc="lower left")
    figure.suptitle("ResNet-18 / CIFAR-10, retrained baseline, sorted mapping: LoRA with and without BN recalibration under CTT faults", fontsize=13)
    figure.text(0.5, 0.005, "Means ± 1 sample SD. Base arms: 3 patterns. LoRA arms: 3 patterns × 2 training seeds. Transfers: 6 adapters × 2 unseen patterns. Test split (10,000 images).",
                ha="center", fontsize=9, color="#444444")
    figure.tight_layout(rect=(0, 0.03, 1, 0.95))
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"lora14b_controls.{extension}", dpi=150)
    plt.close(figure)


def run_controls(config, project_root):
    config.validate()
    root = Path(project_root)
    output = root / config.results_root / config.run_id
    if output.exists():
        raise FileExistsError(f"{output} exists; choose a new run_id")
    data = load_inputs(root, config)
    result = analyze(data, config)
    output.mkdir(parents=True)
    write_json(output / "config.json", asdict(config))
    files = sorted((root / "src/fault_lora").rglob("*.py")) + [root / "scripts/analyze_device_lora_controls.py"]
    write_json(output / "source_sha256.json", {str(path.relative_to(root)): sha256_file(path) for path in files})
    write_json(output / "inputs_sha256.json", data["input_sha256"])
    write_json(output / "analysis.json", result)
    with (output / "conditions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(table_rows(result))
    plot(result, output)
    again = analyze(load_inputs(root, config), config)
    require(json.loads(json.dumps(again)) == json.loads((output / "analysis.json").read_text()), "Analysis does not reproduce")
    with (output / "conditions.csv").open(newline="") as stream:
        require(list(csv.DictReader(stream)) == table_rows(result), "CSV and JSON disagree")
    accepted = compare_source_hashes(root, json.loads((output / "source_sha256.json").read_text()), "Source changed during the analysis")
    write_json(output / "verification.json", {"status": "passed", "matrix_runs_reverified": data["verification"]["runs_verified"], "transfers_reverified": data["verification"]["transfers_verified"],
                                              "control_runs_checked": len(data["controls"]), "analysis_reproduced": True, "csv_matches_json": True,
                                              "inputs_unchanged": data["input_sha256"] == load_inputs(root, config)["input_sha256"],
                                              "plots": {f"lora14b_controls.{e}": sha256_file(output / f"lora14b_controls.{e}") for e in ("png", "pdf")},
                                              "accepted_source_hash_changes": unique_changes(accepted)})
    write_json(output / "status.json", {"status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    return result


def main(project_root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18_cifar10_lora14b_controls.json"))
    args = parser.parse_args()
    run_controls(DeviceLoraControlsConfig(**json.loads((Path(project_root) / args.config).read_text())), project_root)
