"""Offline checks for Step 14b: LoRA on Step 14a device-model bases (faulty and BN-recalibrated faulty) and transfer."""

import copy
import dataclasses
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from fault_lora.evaluation.device_fault_sweep import DeviceFaultSweepConfig, run_device_fault_sweep
from fault_lora.training.device_recovery_matrix import DeviceRecoveryMatrixConfig, run_device_matrix, transfer_plan, verify_device_matrix
from fault_lora.training.recovery import RecoveryConfig
from test_level_faults import tiny_project
from test_lora_matrix import TinyCIFAR


class DeviceRecoveryTests(unittest.TestCase):
    def test_lora_on_device_bases_with_and_without_bn_recalibration_and_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, encoding, prepare = tiny_project(root)
            for name in ("scripts/run_device_fault_sweep.py", "scripts/run_lora_recovery.py", "scripts/run_device_lora_matrix.py"):
                (root / name).write_text("synthetic test input\n")

            def prepare_with_references(project_root, config):
                result = list(prepare(project_root, config))
                result[4] = {split: {"clean": result[3]["measurements"][split], "clustered_no_faults": result[3]["measurements"][split]} for split in ("validation", "test")}
                return tuple(result)

            sweep = DeviceFaultSweepConfig(run_id="tiny-14a", fault_models=[{"model_id": "ctt-rn1p76", "device": "ctt_maxnvm2019", "read_noise_ua": 1.76}],
                                           mappings=["sorted"], seeds=[5, 6], step11c_bn_results="results/tiny-11c", calibration_examples=20, calibration_batch_size=10,
                                           evaluation_batch_size=10, device="cpu", num_workers=0, cpu_threads=1)
            runs = [{"base_kind": kind, "pattern_id": f"ctt-rn1p76-sorted-seed{seed}", "rank": 2, "alpha": 2.0, "seed": 42}
                    for seed in (5, 6) for kind in ("device-faulty", "device-bn-faulty")]
            matrix = DeviceRecoveryMatrixConfig(matrix_id="tiny-14b", run_id_prefix="tiny-lora14b", runs=runs, source_sweep_results="results/tiny-14a",
                                                source_audit_results=sweep.source_audit_results, epochs=1, batch_size=10, evaluation_batch_size=10, device="cpu",
                                                num_workers=0, cpu_threads=1, transfers=[{"adapter_run": 0, "pattern_id": "ctt-rn1p76-sorted-seed6"},
                                                                                         {"adapter_run": 1, "pattern_id": "ctt-rn1p76-sorted-seed6"}])
            model = lambda *a, **k: copy.deepcopy(template)
            with patch("fault_lora.evaluation.device_fault_sweep.prepare_retrained_sources", side_effect=prepare), \
                    patch("fault_lora.evaluation.device_fault_sweep.CIFAR10", TinyCIFAR), patch("fault_lora.evaluation.device_fault_sweep.build_resnet18", side_effect=model), \
                    patch("fault_lora.training.retrained_bases.prepare_retrained_sources", side_effect=prepare_with_references), \
                    patch("fault_lora.training.recovery.CIFAR10", TinyCIFAR), patch("fault_lora.training.recovery.build_resnet18", side_effect=model):
                run_device_fault_sweep(sweep, root)
                rows, transfers = run_device_matrix(matrix, root)
                with self.assertRaises(FileExistsError):
                    run_device_matrix(matrix, root)
                self.assertEqual(verify_device_matrix(root, matrix)["status"], "passed")
                # Bases: before-LoRA accuracy is exactly the Step 14a measurement of that base (no repair / BN recalibrated).
                records = {r["record_id"]: r for r in json.loads((root / "results/tiny-14a/measurements.json").read_text())}
                for row, run in zip(rows, runs):
                    expected = records[run["pattern_id"]]["bn_recalibrated" if run["base_kind"] == "device-bn-faulty" else "no_repair"]
                    self.assertEqual(row["test_accuracy_before"], expected["test"]["accuracy"])
                    self.assertEqual(row["validation_accuracy_before"], expected["validation"]["accuracy"])
                from fault_lora.training import recovery
                bn = RecoveryConfig(run_id="x", base_kind="device-bn-faulty", pattern_id="ctt-rn1p76-sorted-seed5", source_sweep_results="results/tiny-14a",
                                    source_audit_results=sweep.source_audit_results)
                encoding_, _, _, _, _, paths, _ = recovery.prepare_sources(root, bn)
                state = recovery.build_base_state(bn, encoding_, paths)
                plain = recovery.build_base_state(RecoveryConfig(**{**bn.__dict__, "base_kind": "device-faulty"}), encoding_, paths)
                changed = {name for name in state if not torch.equal(state[name], plain[name])}
                self.assertTrue(changed and all(name.rsplit(".", 1)[-1] in ("running_mean", "running_var", "num_batches_tracked") for name in changed))
                for bad in ({"pattern_id": "ctt-rn1p76-sorted-seed9"}, {"source_audit_results": "results/other-audit"}):
                    with self.subTest(bad=bad), self.assertRaises(AssertionError):
                        recovery.prepare_sources(root, RecoveryConfig(**{**bn.__dict__, **bad}))
            self.assertEqual([t["base_kind"] for t in transfers], ["device-faulty", "device-bn-faulty"])
            self.assertEqual([t["condition"] for t in transfers], ["ctt-rn1p76"] * 2)
            self.assertEqual(transfers[1]["result"]["without_adapter"], records["ctt-rn1p76-sorted-seed6"]["bn_recalibrated"])
            self.assertEqual(len(transfer_plan(matrix)), 2)

    def test_invalid_matrices_rejected(self):
        base = dict(matrix_id="m", runs=[{"base_kind": "device-faulty", "pattern_id": "p1", "rank": 4, "alpha": 4.0, "seed": 42}])
        DeviceRecoveryMatrixConfig(**base).validate()
        for change in ({"runs": [{"base_kind": "retrained-faulty", "pattern_id": "p1", "rank": 4, "alpha": 4.0, "seed": 42}]},
                       {"transfers": [{"adapter_run": 0, "pattern_id": "p1"}]}, {"transfers": [{"adapter_run": 3, "pattern_id": "p2"}]},
                       {"transfers": [{"adapter_run": 0, "pattern_id": "p2"}, {"adapter_run": 0, "pattern_id": "p2"}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                DeviceRecoveryMatrixConfig(**{**base, **change}).validate()


class DeviceLoraControlsTests(unittest.TestCase):
    def test_analysis_pairs_arms_signs_transfers_and_controls(self):
        from fault_lora.evaluation.device_lora_controls import DeviceLoraControlsConfig, run_controls
        from fault_lora.training.recovery import run_recovery
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, encoding, prepare = tiny_project(root)
            for name in ("scripts/run_device_fault_sweep.py", "scripts/run_lora_recovery.py", "scripts/run_device_lora_matrix.py", "scripts/analyze_device_lora_controls.py"):
                (root / name).write_text("synthetic test input\n")

            def prepare_with_references(project_root, config):
                result = list(prepare(project_root, config))
                result[4] = {split: {"clean": result[3]["measurements"][split], "clustered_no_faults": result[3]["measurements"][split]} for split in ("validation", "test")}
                return tuple(result)

            models = [{"model_id": "ctt-cell", "device": "ctt_maxnvm2019", "read_noise_ua": 0.0}, {"model_id": "ctt-rn1p76", "device": "ctt_maxnvm2019", "read_noise_ua": 1.76}]
            sweep = DeviceFaultSweepConfig(run_id="tiny-14a", fault_models=models, mappings=["sorted"], seeds=[5, 6, 7], step11c_bn_results="results/tiny-11c",
                                           calibration_examples=20, calibration_batch_size=10, evaluation_batch_size=10, device="cpu", num_workers=0, cpu_threads=1)
            runs = [{"base_kind": kind, "pattern_id": f"ctt-rn1p76-sorted-seed{p}", "rank": 2, "alpha": 2.0, "seed": s}
                    for p in (5, 6, 7) for s in (42, 43) for kind in ("device-faulty", "device-bn-faulty")]
            transfers = [{"adapter_run": i, "pattern_id": f"ctt-rn1p76-sorted-seed{q}"} for i, r in enumerate(runs) for q in (5, 6, 7) if not r["pattern_id"].endswith(f"seed{q}")]
            shared = dict(epochs=1, batch_size=10, evaluation_batch_size=10, device="cpu", num_workers=0, cpu_threads=1)
            matrix = DeviceRecoveryMatrixConfig(matrix_id="tiny-14b", run_id_prefix="tiny-lora14b", runs=runs, transfers=transfers, source_sweep_results="results/tiny-14a",
                                                source_audit_results=sweep.source_audit_results, **shared)
            (root / "configs").mkdir(exist_ok=True)
            (root / "configs/tiny-14b.json").write_text(json.dumps(dataclasses.asdict(matrix)))
            model = lambda *a, **k: copy.deepcopy(template)
            with patch("fault_lora.evaluation.device_fault_sweep.prepare_retrained_sources", side_effect=prepare), \
                    patch("fault_lora.evaluation.device_fault_sweep.CIFAR10", TinyCIFAR), patch("fault_lora.evaluation.device_fault_sweep.build_resnet18", side_effect=model), \
                    patch("fault_lora.training.retrained_bases.prepare_retrained_sources", side_effect=prepare_with_references), \
\
                    patch("fault_lora.training.recovery.CIFAR10", TinyCIFAR), patch("fault_lora.training.recovery.build_resnet18", side_effect=model):
                run_device_fault_sweep(sweep, root)
                run_device_matrix(matrix, root)
                for seed in (42, 43):
                    with patch("fault_lora.training.recovery.prepare_sources", side_effect=prepare_with_references):
                        run_recovery(RecoveryConfig(run_id=f"tiny-control-train{seed}", base_kind="retrained-clustered", pattern_id=None, rank=4, alpha=4.0, seed=seed,
                                                    source_sweep_results="results/tiny-sweep", source_audit_results=sweep.source_audit_results, **shared), root)
                config = DeviceLoraControlsConfig(run_id="tiny-14b-controls", matrix_config="configs/tiny-14b.json", step14a_results="results/tiny-14a",
                                                  conditions=["ctt-rn1p76"], pattern_seeds=[5, 6, 7], control_runs=["tiny-control-train42", "tiny-control-train43"])
                result = run_controls(config, root)
            output = root / "results/tiny-14b-controls"
            self.assertEqual(json.loads((output / "verification.json").read_text())["status"], "passed")
            records = {r["record_id"]: r for r in json.loads((root / "results/tiny-14a/measurements.json").read_text())}
            metrics = {(m["base_kind"], m["pattern_id"], m["config"]["seed"]): m for m in
                       (json.loads((root / "results" / f"tiny-lora14b-{r['base_kind']}-{r['pattern_id']}-r2-train{r['seed']}" / "metrics.json").read_text()) for r in runs)}
            test = result["conditions"]["ctt-rn1p76"]["splits"]["test"]
            expected = [100 * (metrics[("device-bn-faulty", f"ctt-rn1p76-sorted-seed{p}", s)]["after"]["test"]["accuracy"]
                               - records[f"ctt-rn1p76-sorted-seed{p}"]["bn_recalibrated"]["test"]["accuracy"]) for p in (5, 6, 7) for s in (42, 43)]
            self.assertEqual(test["differences"]["bn_lora_minus_bn"]["pairs"], expected)
            self.assertEqual(test["differences"]["bn_lora_minus_bn"]["positive"], sum(v > 0 for v in expected))
            self.assertEqual(test["transfer"]["lora"]["num_evaluations"], 12)
            self.assertAlmostEqual(test["arms"]["no_repair"]["mean"], sum(records[f"ctt-rn1p76-sorted-seed{p}"]["no_repair"]["test"]["accuracy"] for p in (5, 6, 7)) / 3)
            self.assertEqual(result["reference"]["test"]["condition"], "ctt-cell")
            self.assertTrue((output / "lora14b_controls.png").stat().st_size > 1000)
            with self.assertRaises(FileExistsError):
                run_controls(config, root)


if __name__ == "__main__":
    unittest.main()
