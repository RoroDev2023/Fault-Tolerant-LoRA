"""Offline checks for Step 14a: CTT device-model faults through the unified level-dependent path."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from fault_lora.evaluation.device_fault_sweep import DeviceFaultSweepConfig, aggregate, plan, run_device_fault_sweep, verify
from test_level_faults import tiny_project
from test_lora_matrix import TinyCIFAR


class DeviceFaultSweepTests(unittest.TestCase):
    def test_offline_ctt_sweep_is_audited_verified_and_paired(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template, encoding, prepare = tiny_project(root)
            (root / "scripts/run_device_fault_sweep.py").write_text("synthetic test input\n")
            models = [{"model_id": "ctt-rn1p29", "device": "ctt_maxnvm2019", "read_noise_ua": 1.29},
                      {"model_id": "ctt-rn1p76", "device": "ctt_maxnvm2019", "read_noise_ua": 1.76}]
            options = dict(fault_models=models, seeds=[5, 6], step11c_bn_results="results/tiny-11c", calibration_examples=20, calibration_batch_size=10,
                           evaluation_batch_size=10, device="cpu", num_workers=0, cpu_threads=1)
            config = DeviceFaultSweepConfig(run_id="tiny-14a", **options)
            with patch("fault_lora.evaluation.device_fault_sweep.prepare_retrained_sources", side_effect=prepare), \
                    patch("fault_lora.evaluation.device_fault_sweep.CIFAR10", TinyCIFAR), \
                    patch("fault_lora.evaluation.device_fault_sweep.build_resnet18", side_effect=lambda *a, **k: copy.deepcopy(template)):
                records = run_device_fault_sweep(config, root)
                with self.assertRaises(FileExistsError):
                    run_device_fault_sweep(config, root)
            results = root / "results/tiny-14a"
            self.assertEqual(json.loads((results / "verification.json").read_text())["status"], "passed")
            self.assertEqual([r["record_id"] for r in records], [e["record_id"] for e in plan(config)])
            self.assertEqual(len(records), 2 * 2 * 2)
            saved_models = json.loads((results / "fault_models.json").read_text())
            self.assertEqual(saved_models["ctt-rn1p29"]["parameters"]["read_noise_ua"], 1.29)
            for record in records:
                pattern = torch.load(root / record["pattern"], weights_only=True)
                self.assertEqual(pattern["kind"], "static_adjacent_physical_levels_device_v1")
                audit = json.loads((results / "audit" / f"{record['record_id']}.json").read_text())
                self.assertTrue(audit["passed"])
                self.assertEqual(audit["checks"]["level0_transitions"]["count"], 0)
            by_id = {r["record_id"]: r for r in records}
            summary = aggregate(records, json.loads((results / "reference.json").read_text()), config)
            group = next(g for g in summary["groups"] if g["model_id"] == "ctt-rn1p76" and g["mapping"] == "frequent-at-0")
            pairs = [100 * (by_id[f"ctt-rn1p76-frequent-at-0-seed{s}"]["bn_recalibrated"]["test"]["accuracy"]
                            - by_id[f"ctt-rn1p76-sorted-seed{s}"]["bn_recalibrated"]["test"]["accuracy"]) for s in (5, 6)]
            self.assertAlmostEqual(group["splits"]["test"]["minus_sorted"]["bn_recalibrated_percentage_points"]["mean"], sum(pairs) / 2)
            self.assertTrue((results / "device_faults.png").stat().st_size > 1000)
            tampered = json.loads((results / "fault_models.json").read_text())
            tampered["ctt-rn1p29"]["p_up"][3] *= 2
            (results / "fault_models.json").write_text(json.dumps(tampered))
            with self.assertRaises(AssertionError):
                verify(root, config)

    def test_invalid_configuration_rejected(self):
        DeviceFaultSweepConfig().validate()
        base = DeviceFaultSweepConfig()
        for change in ({"mappings": ["frequent-at-0", "sorted"]}, {"mappings": ["sorted", "gray"]}, {"seeds": [1, 1]},
                       {"fault_models": [{"model_id": "x", "device": "ctt_maxnvm2019", "level0_safe": True}]},
                       {"fault_models": [{"model_id": "x", "device": "ctt_maxnvm2019", "colour": 1}]},
                       {"fault_models": base.fault_models + [base.fault_models[0]]}, {"run_id": "../x"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                DeviceFaultSweepConfig(**{**base.__dict__, **change}).validate()


if __name__ == "__main__":
    unittest.main()
