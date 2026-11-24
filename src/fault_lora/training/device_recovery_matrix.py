"""Step 14b: LoRA recovery matrix on Step 14a device-model (CTT) bases, plus unseen-pattern transfer.

Every run is an unchanged Step 11c recovery run (recovery.run_recovery through
recovery_matrix.run_config) on base_kind "device-faulty" (LoRA on the faulty
base) or "device-bn-faulty" (BN recalibration, then LoRA). Transfers evaluate a
trained adapter, with no training, on another saved pattern of the same CTT
condition and the same base kind (recovery.evaluate_adapter_on_base).
"""

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import torch

from fault_lora.evaluation.clustered_baseline import sha256_file, write_json
from fault_lora.evaluation.fault_checks import require
from fault_lora.training import recovery
from fault_lora.training.device_bases import DEVICE_KINDS
from fault_lora.training.recovery_matrix import MatrixConfig, matrix_plan, run_config, summary_row, verify_matrix, write_summary


@dataclass
class DeviceRecoveryMatrixConfig(MatrixConfig):
    transfers: list = field(default_factory=list)

    def validate(self):
        super().validate()
        if any(run["base_kind"] not in DEVICE_KINDS for run in self.runs):
            raise ValueError(f"Step 14b runs use base kinds {DEVICE_KINDS}")
        seen = set()
        for transfer in self.transfers:
            if not isinstance(transfer, dict) or set(transfer) != {"adapter_run", "pattern_id"}:
                raise ValueError("Each transfer declares exactly adapter_run and pattern_id")
            index = transfer["adapter_run"]
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self.runs):
                raise ValueError("adapter_run must index a declared run")
            if transfer["pattern_id"] == self.runs[index]["pattern_id"] or not isinstance(transfer["pattern_id"], str):
                raise ValueError("A transfer must evaluate on another saved pattern")
            key = (index, transfer["pattern_id"])
            if key in seen:
                raise ValueError("Duplicate transfer")
            seen.add(key)


def condition_of(pattern_id, records):
    return next(record["model_id"] for record in records if record["record_id"] == pattern_id)


def transfer_plan(config):
    plan = matrix_plan(config)
    return [{"index": i, "adapter_run_id": plan[t["adapter_run"]]["run_id"], "base_kind": plan[t["adapter_run"]]["base_kind"],
             "adapter_pattern_id": plan[t["adapter_run"]]["pattern_id"], "adapter_seed": plan[t["adapter_run"]]["seed"], "pattern_id": t["pattern_id"]}
            for i, t in enumerate(config.transfers)]


def verify_device_matrix(root, config):
    root = Path(root)
    verification = verify_matrix(root, config)
    results_dir = root / config.results_root / config.matrix_id
    transfers = json.loads((results_dir / "transfers.json").read_text())
    plan = transfer_plan(config)
    require([{k: t[k] for k in plan[0]} for t in transfers] == plan if plan else transfers == [], "Transfers are incomplete or reordered")
    rows = {row["run_id"]: row for row in json.loads((results_dir / "summary.json").read_text())}
    for transfer in transfers:
        metrics = json.loads((root / config.results_root / transfer["adapter_run_id"] / "metrics.json").read_text())
        require(transfer["result"]["adapter_checkpoint_sha256"] == metrics["best_checkpoint_sha256"] == sha256_file(root / metrics["best_checkpoint"]),
                f"Transfer adapter differs from the selected checkpoint: {transfer['adapter_run_id']}")
        require(all(value == 0 for value in transfer["result"]["base_num_correct_difference_from_step7"].values()), "Transfer base differs from its Step 14a measurement")
        require(transfer["adapter_run_id"] in rows, "Transfer adapter is not a matrix run")
    return {**verification, "transfers_verified": len(transfers)}


def run_device_matrix(config, project_root):
    plan = matrix_plan(config)
    transfers_plan = transfer_plan(config)
    root = Path(project_root)
    results_dir = root / config.results_root / config.matrix_id
    existing = [str(path.relative_to(root)) for entry in plan for path in (root / config.results_root / entry["run_id"], root / config.checkpoint_root / entry["run_id"]) if path.exists()]
    if results_dir.exists() or existing:
        raise FileExistsError(f"Matrix or run directories already exist; choose new IDs: {[str(results_dir.relative_to(root))] if results_dir.exists() else existing}")
    sweep = root / config.source_sweep_results
    records = json.loads((sweep / "measurements.json").read_text())
    saved = {record["record_id"]: record for record in records}
    for entry in plan + transfers_plan:
        require(entry["pattern_id"] in saved and saved[entry["pattern_id"]]["mapping"] == "sorted", f"Not a saved sorted Step 14a pattern: {entry['pattern_id']}")
    for transfer in transfers_plan:
        require(condition_of(transfer["pattern_id"], records) == condition_of(transfer["adapter_pattern_id"], records), "Transfers stay within one CTT condition")
    results_dir.mkdir(parents=True)
    started = time.monotonic()
    rows, transfers, current = [], [], None
    write_json(results_dir / "config.json", asdict(config))
    write_json(results_dir / "plan.json", plan)
    write_json(results_dir / "transfer_plan.json", transfers_plan)
    write_json(results_dir / "status.json", {"status": "running", "completed_runs": 0, "planned_runs": len(plan), "completed_transfers": 0,
                                              "planned_transfers": len(transfers_plan), "started_at_utc": datetime.now(timezone.utc).isoformat()})
    try:
        files = sorted((root / "src/fault_lora").rglob("*.py")) + [root / "scripts/run_device_lora_matrix.py", root / "requirements.txt", root / "requirements-macos-arm64.lock.txt"]
        write_json(results_dir / "source_sha256.json", {str(path.relative_to(root)): sha256_file(path) for path in files})
        environment = {"python": platform.python_version(), "platform": platform.platform(), "device": config.device, "cpu_threads": config.cpu_threads,
                       "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "matplotlib")}}
        write_json(results_dir / "environment.json", environment)
        measurements_hash = sha256_file(sweep / "measurements.json")
        for run, entry in zip(config.runs, plan):
            current = entry["run_id"]
            print(json.dumps({"event": "matrix_run_start", **entry, "completed_runs": len(rows), "planned_runs": len(plan)}), flush=True)
            rows.append(summary_row(recovery.run_recovery(run_config(config, run), root)))
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            write_summary(results_dir, rows)
            write_json(results_dir / "status.json", {"status": "running", "completed_runs": len(rows), "planned_runs": len(plan), "completed_transfers": 0,
                                                      "planned_transfers": len(transfers_plan)})
            print(json.dumps({"event": "matrix_run_complete", **rows[-1], "completed_runs": len(rows), "planned_runs": len(plan)}), flush=True)
        by_run = {row["run_id"]: row for row in rows}
        for transfer in transfers_plan:
            current = f"transfer {transfer['index']}"
            metrics = json.loads((root / config.results_root / transfer["adapter_run_id"] / "metrics.json").read_text())
            result = recovery.evaluate_adapter_on_base(root / metrics["best_checkpoint"], transfer["base_kind"], transfer["pattern_id"], root, device=config.device)
            require(all(value == 0 for value in result["base_num_correct_difference_from_step7"].values()), f"Transfer base differs from its Step 14a measurement: {transfer}")
            transfers.append({**transfer, "condition": condition_of(transfer["pattern_id"], records), "result": result})
            require(transfer["adapter_run_id"] in by_run, "Transfer adapter is not a completed run")
            write_json(results_dir / "transfers.json", transfers)
            write_json(results_dir / "status.json", {"status": "running", "completed_runs": len(rows), "planned_runs": len(plan), "completed_transfers": len(transfers),
                                                      "planned_transfers": len(transfers_plan)})
            print(json.dumps({"event": "transfer_complete", "index": transfer["index"], "adapter_run_id": transfer["adapter_run_id"], "pattern_id": transfer["pattern_id"],
                              "gain": result["accuracy_gain_percentage_points"]}), flush=True)
        current = None
        write_json(results_dir / "transfers.json", transfers)
        require(sha256_file(sweep / "measurements.json") == measurements_hash, "Step 14a measurements changed during the matrix")
        verification = verify_device_matrix(root, config)
        write_json(results_dir / "verification.json", verification)
        manifest = {"matrix_id": config.matrix_id, "runs": [{"run_id": row["run_id"], "results": f"{config.results_root}/{row['run_id']}", "checkpoints": f"{config.checkpoint_root}/{row['run_id']}"} for row in rows],
                    "source_artifacts": {"step14a_measurements": {"path": str((sweep / "measurements.json").relative_to(root)), "sha256": measurements_hash}},
                    "run_id_rule": "{run_id_prefix}-{base_kind}-{pattern_id}-r{rank}-train{seed}",
                    "recipe": "Unchanged Step 11c recovery recipe (recovery.run_recovery): rank/alpha per run, epochs, batch, AdamW lr and weight decay, cosine schedule, clipping, validation-only selection with epoch 0 competing.",
                    "transfer_policy": "Evaluation only: a selected adapter on another saved pattern of the same CTT condition and base kind; nothing trained or selected.",
                    "provisional": "CTT 16-level rebuild and read-noise values are provisional pending Akshath's sign-off.",
                    "environment": environment, "completed_runs": len(rows), "completed_transfers": len(transfers), "elapsed_seconds": time.monotonic() - started}
        write_json(results_dir / "manifest.json", manifest)
        write_json(results_dir / "status.json", {"status": "complete", "completed_runs": len(rows), "planned_runs": len(plan), "completed_transfers": len(transfers),
                                                  "planned_transfers": len(transfers_plan), "completed_at_utc": datetime.now(timezone.utc).isoformat()})
        print(json.dumps({"event": "device_lora_matrix_complete", "matrix_id": config.matrix_id, "completed_runs": len(rows), "completed_transfers": len(transfers),
                          "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)
        return rows, transfers
    except BaseException as error:
        write_json(results_dir / "status.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", "completed_runs": len(rows), "planned_runs": len(plan),
                                                  "completed_transfers": len(transfers), "planned_transfers": len(transfers_plan), "failed_at": current, "error": repr(error)})
        raise


def main(project_root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18_cifar10_lora14b_matrix.json"))
    args = parser.parse_args()
    run_device_matrix(DeviceRecoveryMatrixConfig(**json.loads((Path(project_root) / args.config).read_text())), project_root)
