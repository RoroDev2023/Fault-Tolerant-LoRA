"""Step 14a: device-model (CTT) faults on the retrained ResNet-18, sorted vs most-frequent-at-level-0 mapping.

Evaluation only, same design as Step 13b: for each declared device condition x
mapping x pattern seed, generate a static level-dependent pattern through the one
shared path (device_models -> faults.generate_device_fault_pattern), audit it with
the generalized Step 13b audit, and measure accuracy with no repair and after
BatchNorm recalibration (Step 9b method). No LoRA, no weight training.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import time

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from fault_lora.data.cifar10 import cifar10_transforms
from fault_lora.evaluation.bn_recalibration import InputsOnly, batchnorm_buffer_names, calibration_indices, recalibrate_batchnorm
from fault_lora.evaluation.classification import evaluate_classifier
from fault_lora.evaluation.clustered_baseline import save_torch, sha256_file, write_json
from fault_lora.evaluation.fault_checks import require, require_state_equal
from fault_lora.evaluation.fault_sweep import summarize_values
from fault_lora.evaluation.level_fault_audit import audit_level_pattern
from fault_lora.evaluation.level_fault_errors import pattern_errors
from fault_lora.evaluation.source_hashes import compare_source_hashes, unique_changes
from fault_lora.memory.clustering import decode_state
from fault_lora.memory.device_models import device_model
from fault_lora.memory.faults import DEVICE_KIND, encoding_fingerprint, validate_parameters
from fault_lora.memory.level_faults import MAPPINGS, apply_level_fault_pattern, generate_level_fault_pattern, mapping_report, remap_encoding, summarize_level_fault_pattern
from fault_lora.models.resnet import build_resnet18
from fault_lora.training.baseline import choose_device
from fault_lora.training.recovery import RecoveryConfig
from fault_lora.training.retrained_bases import prepare_retrained_sources


SPLITS = ("validation", "test")
MODEL_KEYS = {"model_id", "device", "read_noise_ua", "l0_gap_ua", "sigma_prog_ua", "sigma_mode", "sigma_over_window", "level0_safe"}
CSV_FIELDS = ["record_id", "model_id", "mapping", "seed", "requested_average_fault_probability", "realized_fault_rate", "actual_corrupted_cells",
              "decoded_weight_changes", "mean_squared_change_per_cell_gap_units", "share_faults_beyond_one_cluster", "split", "accuracy_no_repair",
              "accuracy_bn_recalibrated", "bn_gain_percentage_points"]


def ctt_conditions():
    return [{"model_id": "ctt-cell", "device": "ctt_maxnvm2019", "read_noise_ua": 0.0},
            {"model_id": "ctt-rn0p92", "device": "ctt_maxnvm2019", "read_noise_ua": 0.92},
            {"model_id": "ctt-rn1p29", "device": "ctt_maxnvm2019", "read_noise_ua": 1.29},
            {"model_id": "ctt-rn1p76", "device": "ctt_maxnvm2019", "read_noise_ua": 1.76}]


@dataclass
class DeviceFaultSweepConfig:
    run_id: str = "resnet18-cifar10-ctt-faults-seed1400"
    source_sweep_results: str = "results/resnet18-cifar10-retrained-fault-sweep-seed42"
    source_audit_results: str = "results/resnet18-cifar10-retrained-fault-checks-seed42"
    step11c_bn_results: str = "results/resnet18-cifar10-retrained-bn-recalibration-seed42"
    clean_checkpoint_sha256: str | None = None
    fault_models: list = field(default_factory=ctt_conditions)
    mappings: list = field(default_factory=lambda: ["sorted", "frequent-at-0"])
    seeds: list = field(default_factory=lambda: [1400, 1401, 1402, 1403, 1404])
    num_levels: int = 16
    z_threshold: float = 5.0
    calibration_examples: int = 5000
    calibration_batch_size: int = 250
    calibration_seed: int = 42
    evaluation_batch_size: int = 256
    device: str = "mps"
    cpu_threads: int = 4
    num_workers: int = 2
    data_root: str = "data"
    results_root: str = "results"
    checkpoint_root: str = "checkpoints"

    def validate(self):
        if not isinstance(self.run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.run_id):
            raise ValueError("run_id must be a simple directory name")
        identifiers = [spec.get("model_id") if isinstance(spec, dict) else None for spec in self.fault_models]
        if not self.fault_models or len(set(identifiers)) != len(identifiers) or any(
                not isinstance(spec, dict) or not set(spec) <= MODEL_KEYS or "device" not in spec or not re.fullmatch(r"[a-z0-9-]+", str(spec.get("model_id"))) for spec in self.fault_models):
            raise ValueError("fault_models must be distinct {model_id, device, options} entries")
        for spec in self.fault_models:
            build_model(spec, self.num_levels)
        if not self.mappings or len(set(self.mappings)) != len(self.mappings) or not set(self.mappings) <= set(MAPPINGS) or self.mappings[0] != "sorted":
            raise ValueError("mappings must be distinct, from MAPPINGS, and start with 'sorted' (the pairing baseline)")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct")
        for seed in self.seeds + [self.calibration_seed]:
            validate_parameters(0, seed)
        if not self.z_threshold > 0:
            raise ValueError("z_threshold must be positive")
        if self.calibration_examples % self.calibration_batch_size:
            raise ValueError("calibration_examples must be a multiple of calibration_batch_size")
        if self.device not in ("cpu", "mps", "cuda", "auto"):
            raise ValueError("Invalid device")


def build_model(spec, num_levels):
    options = {key: value for key, value in spec.items() if key not in ("model_id", "device")}
    return device_model(spec["device"], num_levels, **options)


def plan(config):
    """Declared order: model, then seed, then mapping, so mappings on one seed are adjacent."""
    return [{"record_id": f"{spec['model_id']}-{mapping}-seed{seed}", "model_id": spec["model_id"], "fault_model_spec": spec, "mapping": mapping, "seed": seed}
            for spec in config.fault_models for seed in config.seeds for mapping in config.mappings]


def summary_counts(summary):
    return {key: value for key, value in summary.items() if key != "layers"}


def aggregate(records, reference, config):
    """Per model x mapping: mean and sample SD over seeds; paired differences against the sorted mapping."""
    groups = []
    baseline = config.mappings[0]
    for spec in config.fault_models:
        for mapping in config.mappings:
            group = [r for r in records if r["model_id"] == spec["model_id"] and r["mapping"] == mapping]
            require([r["seed"] for r in group] == config.seeds, "Aggregate group is incomplete")
            entry = {"model_id": spec["model_id"], "fault_model_spec": spec, "mapping": mapping, "num_patterns": len(group),
                     "realized_fault_rate": summarize_values([r["counts"]["realized_fault_rate"] for r in group]),
                     "requested_average_fault_probability": summarize_values([r["counts"]["requested_average_fault_probability"] for r in group]),
                     "mean_squared_change_per_cell_gap_units": summarize_values([r["weight_error"]["mean_squared_change_per_cell_gap_units"] for r in group]),
                     "share_faults_beyond_one_cluster": summarize_values([r["weight_error"]["share_faults_beyond_one_cluster"] for r in group]),
                     "splits": {}}
            for split in SPLITS:
                no_repair = [r["no_repair"][split]["accuracy"] for r in group]
                bn = [r["bn_recalibrated"][split]["accuracy"] for r in group]
                entry["splits"][split] = {
                    "accuracy_no_repair": summarize_values(no_repair), "accuracy_bn_recalibrated": summarize_values(bn),
                    "damage_no_repair_percentage_points": summarize_values([100 * (reference["no_repair"][split]["accuracy"] - a) for a in no_repair]),
                    "damage_bn_recalibrated_percentage_points": summarize_values([100 * (reference["bn_recalibrated"][split]["accuracy"] - a) for a in bn]),
                    "bn_gain_percentage_points": summarize_values([100 * (b - a) for a, b in zip(no_repair, bn)])}
                if mapping != baseline:
                    paired = {r["seed"]: r for r in records if r["model_id"] == spec["model_id"] and r["mapping"] == baseline}
                    entry["splits"][split]["minus_" + baseline] = {
                        mode: summarize_values([100 * (r[key][split]["accuracy"] - paired[r["seed"]][key][split]["accuracy"]) for r in group])
                        for mode, key in (("no_repair_percentage_points", "no_repair"), ("bn_recalibrated_percentage_points", "bn_recalibrated"))}
            groups.append(entry)
    return {"groups": groups, "reference": {k: reference[k] for k in ("no_repair", "bn_recalibrated")},
            "variability": "Sample standard deviation across the declared pattern seeds (ddof=1). Not a confidence interval.",
            "pairing": f"Differences against '{baseline}' pair the same device condition and seed (one uniform per cell position in both mappings)."}


def csv_rows(records):
    rows = []
    for r in records:
        for split in SPLITS:
            rows.append({name: "" if value is None else str(value) for name, value in {
                "record_id": r["record_id"], "model_id": r["model_id"], "mapping": r["mapping"], "seed": r["seed"],
                "requested_average_fault_probability": r["counts"]["requested_average_fault_probability"], "realized_fault_rate": r["counts"]["realized_fault_rate"],
                "actual_corrupted_cells": r["counts"]["actual_corrupted_cells"], "decoded_weight_changes": r["counts"]["decoded_weight_changes"],
                "mean_squared_change_per_cell_gap_units": r["weight_error"]["mean_squared_change_per_cell_gap_units"],
                "share_faults_beyond_one_cluster": r["weight_error"]["share_faults_beyond_one_cluster"], "split": split,
                "accuracy_no_repair": r["no_repair"][split]["accuracy"], "accuracy_bn_recalibrated": r["bn_recalibrated"][split]["accuracy"],
                "bn_gain_percentage_points": 100 * (r["bn_recalibrated"][split]["accuracy"] - r["no_repair"][split]["accuracy"])}.items()})
    return rows


STYLE = {"sorted": ("#2a78d6", "o", "-", "Sorted mapping"), "frequent-at-0": ("#1baf7a", "D", "-.", "Most frequent cluster on level 0")}
LABELS = {"ctt-cell": "cell only", "ctt-rn0p92": "+0.92 µA\nread noise", "ctt-rn1p29": "+1.29 µA\nread noise", "ctt-rn1p76": "+1.76 µA\nread noise"}


def plot(summary, output_dir, split="test"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups, reference = summary["groups"], summary["reference"]
    models = list(dict.fromkeys(g["model_id"] for g in groups))
    mappings = list(dict.fromkeys(g["mapping"] for g in groups))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    offsets = {m: (i - (len(mappings) - 1) / 2) * 0.08 for i, m in enumerate(mappings)}
    panels = [("realized_fault_rate", "Realized cell fault rate (%)", None), ("accuracy_no_repair", "Test accuracy, no repair (%)", "no_repair"),
              ("accuracy_bn_recalibrated", "Test accuracy after BN recalibration (%)", "bn_recalibrated")]
    for axis, (key, title, ref_key) in zip(axes, panels):
        for mapping in mappings:
            color, marker, style, label = STYLE.get(mapping, ("#555555", "o", "-", mapping))
            rows = [next(g for g in groups if g["model_id"] == m and g["mapping"] == mapping) for m in models]
            stats = [row[key] if key == "realized_fault_rate" else row["splits"][split][key] for row in rows]
            axis.errorbar([i + offsets[mapping] for i in range(len(models))], [100 * x["mean"] for x in stats], yerr=[100 * (x["sample_std"] or 0) for x in stats],
                          color=color, marker=marker, linestyle=style, linewidth=2, markersize=8, capsize=3, label=label)
        if ref_key:
            axis.axhline(100 * reference[ref_key][split]["accuracy"], color="#555555", linestyle=":", linewidth=1.5,
                         label=f"Fault-free {'BN-recalibrated ' if ref_key == 'bn_recalibrated' else ''}reference: {100 * reference[ref_key][split]['accuracy']:.2f}%")
        else:
            axis.set_yscale("log")
        axis.set_title(title, fontsize=12)
        axis.set_xticks(range(len(models)))
        axis.set_xticklabels([LABELS.get(m, m) for m in models], fontsize=9)
        axis.set_xlabel("CTT MaxNVM chip, 16 levels (provisional rebuild)")
        axis.grid(color="#dddddd", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=8.5, frameon=False, loc="lower left" if ref_key else "upper left")
    figure.suptitle("ResNet-18 / CIFAR-10, retrained baseline: CTT device faults (16-level cells), sorted vs most-frequent-cluster-on-level-0 mapping", fontsize=13)
    figure.text(0.5, 0.005, "Means ± 1 sample SD over 5 pattern seeds; mappings offset slightly on x. Test split (10,000 images).", ha="center", fontsize=9, color="#444444")
    figure.tight_layout(rect=(0, 0.03, 1, 0.95))
    for extension in ("png", "pdf"):
        figure.savefig(output_dir / f"device_faults.{extension}", dpi=150)
    plt.close(figure)


def verify(root, config):
    root = Path(root)
    results_dir = root / config.results_root / config.run_id
    records = json.loads((results_dir / "measurements.json").read_text())
    require([r["record_id"] for r in records] == [entry["record_id"] for entry in plan(config)], "Measurements incomplete or reordered")
    manifest = json.loads((results_dir / "manifest.json").read_text())
    encodings = {}
    for mapping, item in manifest["encodings"].items():
        require(sha256_file(root / item["path"]) == item["sha256"], f"Saved {mapping} encoding changed")
        encodings[mapping] = torch.load(root / item["path"], map_location="cpu", weights_only=False)
        require(encoding_fingerprint(encodings[mapping]) == item["fingerprint"], f"{mapping} fingerprint differs")
    for mapping in encodings:
        require_state_equal(decode_state(encodings[mapping]), decode_state(encodings["sorted"]), f"Fault-free decoding under {mapping}")
    models = json.loads((results_dir / "fault_models.json").read_text())
    for record in records:
        require(record == json.loads((results_dir / "conditions" / f"{record['record_id']}.json").read_text()), f"Individual and combined records disagree: {record['record_id']}")
        path = root / record["pattern"]
        require(sha256_file(path) == record["pattern_sha256"], f"Pattern file changed: {record['record_id']}")
        pattern = torch.load(path, map_location="cpu", weights_only=True)
        require(pattern["kind"] == DEVICE_KIND and pattern["seed"] == record["seed"] and pattern["fault_model"] == models[record["model_id"]],
                f"Pattern settings differ: {record['record_id']}")
        require(summary_counts(summarize_level_fault_pattern(encodings[record["mapping"]], pattern)) == record["counts"], f"Pattern counts differ: {record['record_id']}")
        require(json.loads((results_dir / "audit" / f"{record['record_id']}.json").read_text())["passed"], f"Audit not passed: {record['record_id']}")
        require(record["non_batchnorm_state_preserved"], f"BN recalibration changed other state: {record['record_id']}")
    for model_id, saved in models.items():
        spec = next(s for s in config.fault_models if s["model_id"] == model_id)
        require(build_model(spec, config.num_levels).to_dict() == saved, f"Fault model {model_id} no longer reproduces from its spec")
    reference = json.loads((results_dir / "reference.json").read_text())
    require(json.loads((results_dir / "aggregate.json").read_text()) == json.loads(json.dumps(aggregate(records, reference, config))), "Aggregate differs from records")
    with (results_dir / "measurements.csv").open(newline="") as stream:
        require(list(csv.DictReader(stream)) == csv_rows(records), "CSV and JSON measurements disagree")
    for name, item in manifest["source_artifacts"].items():
        require(sha256_file(root / item["path"]) == item["sha256"], f"Input artifact changed: {name}")
    accepted = compare_source_hashes(root, json.loads((results_dir / "source_sha256.json").read_text()), "Source code changed during the run")
    return {"status": "passed", "records_verified": len(records), "patterns_rehashed_and_resummarized": len(records), "audits_passed": len(records),
            "fault_models_reproduced_from_specs": len(models), "fault_free_decoding_identical_under_all_mappings": True, "aggregate_recomputed": True,
            "csv_matches_json": True, "source_artifacts_verified": len(manifest["source_artifacts"]), "source_code_unchanged": not accepted,
            "accepted_source_hash_changes": unique_changes(accepted)}


def run_device_fault_sweep(config, project_root):
    config.validate()
    root = Path(project_root)
    device = choose_device(config.device)
    torch.set_num_threads(config.cpu_threads)
    results_dir, checkpoint_dir = root / config.results_root / config.run_id, root / config.checkpoint_root / config.run_id
    if results_dir.exists() or checkpoint_dir.exists():
        raise FileExistsError("Run directories already exist; choose a new run_id")
    for directory in (results_dir / "conditions", results_dir / "audit", checkpoint_dir / "patterns", checkpoint_dir / "encodings", checkpoint_dir / "batchnorm"):
        directory.mkdir(parents=True)
    started = time.monotonic()
    entries, records = plan(config), []
    write_json(results_dir / "config.json", asdict(config))
    write_json(results_dir / "plan.json", entries)
    write_json(results_dir / "status.json", {"status": "running", "completed": 0, "planned": len(entries), "started_at_utc": datetime.now(timezone.utc).isoformat()})
    try:
        files = sorted((root / "src/fault_lora").rglob("*.py")) + [root / "scripts/run_device_fault_sweep.py", root / "requirements.txt", root / "requirements-macos-arm64.lock.txt"]
        write_json(results_dir / "source_sha256.json", {str(path.relative_to(root)): sha256_file(path) for path in files})
        environment = {"python": platform.python_version(), "platform": platform.platform(), "device": str(device), "cpu_threads": config.cpu_threads,
                       "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy")}}
        write_json(results_dir / "environment.json", environment)
        source = RecoveryConfig(run_id="device-fault-source-check", base_kind="retrained-clustered", pattern_id=None, source_sweep_results=config.source_sweep_results,
                                source_audit_results=config.source_audit_results, clean_checkpoint_sha256=config.clean_checkpoint_sha256)
        encoding, metadata, split, zero_record, _, source_paths, source_hashes = prepare_retrained_sources(root, source)
        accepted = list(zero_record.get("accepted_source_hash_changes", []))
        encodings = {mapping: remap_encoding(encoding, mapping) for mapping in config.mappings}
        require(encoding_fingerprint(encodings["sorted"]) == encoding_fingerprint(encoding), "The saved retrained encoding is not the identity (sorted) mapping")
        reference_state = decode_state(encoding)
        for mapping in config.mappings:
            require_state_equal(decode_state(encodings[mapping]), reference_state, f"Fault-free decoding under the {mapping} mapping")
        if "frequent-at-0" in encodings:
            rows = mapping_report(encoding, encodings["frequent-at-0"])
            write_json(results_dir / "mapping_report.json", rows)
        encoding_items = {}
        for mapping in config.mappings:
            path = checkpoint_dir / "encodings" / f"{mapping}.pt"
            save_torch(path, encodings[mapping])
            encoding_items[mapping] = {"path": str(path.relative_to(root)), "sha256": sha256_file(path), "fingerprint": encoding_fingerprint(encodings[mapping])}
        models = {spec["model_id"]: build_model(spec, config.num_levels) for spec in config.fault_models}
        write_json(results_dir / "fault_models.json", {model_id: model.to_dict() for model_id, model in models.items()})
        indices = calibration_indices(split["train"], config.calibration_examples, config.calibration_seed)
        write_json(results_dir / "splits.json", split)
        write_json(results_dir / "calibration_indices.json", indices)
        _, transform = cifar10_transforms(metadata["preprocessing"]["input_size"][-1])
        train_data = CIFAR10(root / config.data_root, train=True, transform=transform, download=False)
        test_data = CIFAR10(root / config.data_root, train=False, transform=transform, download=False)
        require(train_data.classes == test_data.classes == metadata["classes"], "CIFAR-10 class order changed")
        options = {"shuffle": False, "num_workers": config.num_workers, "persistent_workers": config.num_workers > 0, "pin_memory": device.type == "cuda"}
        calibration_loader = DataLoader(InputsOnly(Subset(train_data, indices)), batch_size=config.calibration_batch_size, **options)
        loaders = {"validation": DataLoader(Subset(train_data, split["validation"]), batch_size=config.evaluation_batch_size, **options),
                   "test": DataLoader(Subset(test_data, split["test"]["indices"]), batch_size=config.evaluation_batch_size, **options)}

        def measure(state, label):
            model = build_resnet18(metadata["num_classes"], pretrained=False)
            model.load_state_dict(state, strict=True)
            model.to(device).eval().requires_grad_(False)
            no_repair = {name: evaluate_classifier(model, loader, device) for name, loader in loaders.items()}
            information = recalibrate_batchnorm(model, calibration_loader, device)
            after_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            buffers = batchnorm_buffer_names(model)
            require(all(torch.equal(after_state[name], state[name]) for name in after_state if name not in buffers), f"BN recalibration changed other state: {label}")
            recalibrated = {name: evaluate_classifier(model, loader, device) for name, loader in loaders.items()}
            path = checkpoint_dir / "batchnorm" / f"{label}.pt"
            save_torch(path, {"format_version": 1, "kind": "recalibrated_batchnorm_statistics", "label": label, "statistics": {name: after_state[name] for name in buffers}})
            return no_repair, recalibrated, information, path

        no_repair, recalibrated, information, path = measure(reference_state, "fault-free")
        require(all(no_repair[s]["num_correct"] == zero_record["measurements"][s]["num_correct"] for s in SPLITS), "Fault-free accuracy differs from the Step 11b record")
        step11c = json.loads((root / config.step11c_bn_results / "measurements.json").read_text())
        previous = next(r for r in step11c if r["condition_id"] == "retrained-clustered")
        reference = {"no_repair": no_repair, "bn_recalibrated": recalibrated, "recalibration": information, "batchnorm_statistics": str(path.relative_to(root)),
                     "no_repair_matches_step11b": True,
                     "bn_recalibrated_num_correct_difference_from_step11c": {s: recalibrated[s]["num_correct"] - previous["after"][s]["num_correct"] for s in SPLITS}}
        write_json(results_dir / "reference.json", reference)
        source_paths["step11c_bn_measurements"], source_hashes["step11c_bn_measurements"] = root / config.step11c_bn_results / "measurements.json", sha256_file(root / config.step11c_bn_results / "measurements.json")
        print(json.dumps({"event": "reference_complete", "no_repair": no_repair, "bn_recalibrated": recalibrated,
                          "bn_difference_from_step11c": reference["bn_recalibrated_num_correct_difference_from_step11c"]}), flush=True)
        # The audit's binding check needs the opposite mapping even when only one mapping is run.
        opposite = {mapping: encodings.get(next(m for m in MAPPINGS if m != mapping)) or remap_encoding(encoding, next(m for m in MAPPINGS if m != mapping))
                    for mapping in config.mappings}
        for entry in entries:
            entry_started = time.monotonic()
            current = encodings[entry["mapping"]]
            pattern = generate_level_fault_pattern(current, models[entry["model_id"]], seed=entry["seed"])
            pattern_path = checkpoint_dir / "patterns" / f"{entry['record_id']}.pt"
            save_torch(pattern_path, pattern)
            saved = torch.load(pattern_path, map_location="cpu", weights_only=True)
            state = apply_level_fault_pattern(current, saved)
            summary, checks = audit_level_pattern(current, opposite[entry["mapping"]], pattern, saved, state, z_threshold=config.z_threshold)
            write_json(results_dir / "audit" / f"{entry['record_id']}.json", {"record_id": entry["record_id"], "kind": pattern["kind"], "passed": True, "checks": checks})
            errors = pattern_errors(current, saved)
            weight_error = {**errors, "mean_squared_change_per_cell_gap_units": errors["sum_squared_change_gap_units"] / summary["eligible_cells"],
                            "share_faults_beyond_one_cluster": 1 - errors["cluster_distance_histogram"].get(1, 0) / errors["faulted_cells"] if errors["faulted_cells"] else 0.0}
            faulty_no_repair, faulty_bn, faulty_information, bn_path = measure(state, entry["record_id"])
            records.append({**entry, "counts": summary_counts(summary), "pattern": str(pattern_path.relative_to(root)), "pattern_sha256": sha256_file(pattern_path),
                            "weight_error": weight_error, "no_repair": faulty_no_repair, "bn_recalibrated": faulty_bn, "recalibration": faulty_information,
                            "non_batchnorm_state_preserved": True, "batchnorm_statistics": str(bn_path.relative_to(root)), "batchnorm_statistics_sha256": sha256_file(bn_path),
                            "audit_largest_abs_z": checks["per_level_rates_within_sampling_error"]["largest_abs_z"], "elapsed_seconds": time.monotonic() - entry_started})
            write_json(results_dir / "conditions" / f"{entry['record_id']}.json", records[-1])
            write_json(results_dir / "measurements.json", records)
            write_json(results_dir / "status.json", {"status": "running", "completed": len(records), "planned": len(entries)})
            print(json.dumps({"event": "condition_complete", "record_id": entry["record_id"], "realized_fault_rate": summary["realized_fault_rate"],
                              "test_no_repair": faulty_no_repair["test"]["accuracy"], "test_bn": faulty_bn["test"]["accuracy"],
                              "completed": len(records), "planned": len(entries), "elapsed_seconds": records[-1]["elapsed_seconds"]}), flush=True)
            del state, pattern, saved
        summary = aggregate(records, reference, config)
        write_json(results_dir / "aggregate.json", summary)
        with (results_dir / "measurements.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(csv_rows(records))
        plot(summary, results_dir)
        manifest = {"run_id": config.run_id, "encodings": encoding_items,
                    "source_artifacts": {name: {"path": str(Path(path).relative_to(root)), "sha256": source_hashes[name]} for name, path in source_paths.items()},
                    "pattern_kind": DEVICE_KIND, "method": "Device-model (CTT) static adjacent-level patterns through device_models -> faults.generate_device_fault_pattern; generalized Step 13b audit; no repair, then Step 9b BatchNorm recalibration.",
                    "provisional": "CTT 16-level rebuild (fixed window, flat programmed sigma 1.29 uA, even spacing below L1) and the read-noise values are provisional pending Akshath's sign-off.",
                    "plots": {f"device_faults.{e}": sha256_file(results_dir / f"device_faults.{e}") for e in ("png", "pdf")},
                    "accepted_source_hash_changes": unique_changes(accepted), "environment": environment, "elapsed_seconds": time.monotonic() - started}
        write_json(results_dir / "manifest.json", manifest)
        write_json(results_dir / "verification.json", verify(root, config))
        write_json(results_dir / "status.json", {"status": "complete", "completed": len(records), "planned": len(entries), "completed_at_utc": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"event": "device_fault_sweep_complete", "run_id": config.run_id, "completed": len(records), "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)
        return records
    except BaseException as error:
        write_json(results_dir / "status.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", "completed": len(records),
                                                  "planned": len(entries), "error": repr(error)})
        raise


def main(project_root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18_cifar10_ctt_faults.json"))
    args = parser.parse_args()
    run_device_fault_sweep(DeviceFaultSweepConfig(**json.loads((Path(project_root) / args.config).read_text())), project_root)
