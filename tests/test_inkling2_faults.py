"""Inkling 2 code faults: regions, seeding, +/-0 counting, both modes, storage checksums and the audit."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fault_lora.evaluation.inkling2_fault_audit import audit_pattern
from fault_lora.memory import inkling2_faults as ik
from fault_lora.memory import nvfp4_codes as nv
from fault_lora.memory.device_models import device_model

EXPERTS = 3


def synthetic_source(layers=(0, 6, 18), seed=0):
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for layer in layers:
        for which, (rows, cols) in {"w13": (8, 32), "w2": (8, 16)}.items():
            tensors[ik.checkpoint_name(layer, which)] = torch.randint(0, 256, (EXPERTS, rows, cols // 2), generator=g, dtype=torch.uint8)
            tensors[ik.checkpoint_name(layer, which, "_scale")] = (torch.rand(EXPERTS, rows, cols // 16, generator=g) + 0.5).to(torch.float8_e4m3fn)
            tensors[ik.checkpoint_name(layer, which, "_amax")] = torch.rand(EXPERTS, generator=g) + 1
            tensors[ik.checkpoint_name(layer, which, "_outer_scale_denominator")] = torch.tensor([2688.0])
    return ik.CodeSource(tensors)


class RegionTests(unittest.TestCase):
    def test_region_cell_counts(self):
        self.assertEqual(ik.CELLS_PER_LAYER, 1_019_215_872)
        self.assertEqual(ik.region_cells("all"), 20_384_317_440)
        self.assertEqual(ik.region_cells("looped"), 12_230_590_464)
        self.assertEqual(ik.region_cells("nonlooped"), 8_153_726_976)
        self.assertEqual(ik.REGIONS["nonlooped"], (0, 1, 2, 3, 4, 5, 18, 19))

    def test_storage_estimate(self):
        rows = ik.storage_estimate(ik.region_cells("all"), [0.2])
        self.assertAlmostEqual(rows[0]["sparse_gb"], 20_384_317_440 * 0.2 * 10 / 1e9)


class PatternTests(unittest.TestCase):
    def setUp(self):
        self.source = synthetic_source()

    def generate(self, spec, region="all", layers=(0, 6, 18), seed=7, **kw):
        layers = tuple(l for l in layers if l in ik.REGIONS[region])
        return ik.generate_pattern(self.source, spec, seed=seed, region=region, layers=layers, num_experts=EXPERTS, **kw)

    def test_records_depend_only_on_seed_and_name(self):
        spec = ik.fault_spec("adjacent", probability=0.2)
        everything = self.generate(spec)
        looped = self.generate(spec, region="looped")
        self.assertEqual(looped["layers"], [6])
        for name, record in looped["records"].items():
            self.assertEqual(record, everything["records"][name])
        self.assertNotEqual(self.generate(spec, seed=8)["records"], everything["records"])

    def test_adjacent_semantics_and_zero_sign_flips(self):
        pattern, transitions = self.generate(ik.fault_spec("adjacent", probability=1.0), keep_transitions=True)
        t = pattern["totals"]
        self.assertEqual(t["faults"], t["cells"])
        self.assertEqual(t["value_changes"], t["faults"] - t["zero_sign_flips"])
        self.assertGreater(t["zero_sign_flips"], 0)
        for entry in transitions.values():
            step = entry["after_levels"].long() - entry["before_levels"].long()
            self.assertTrue(torch.all(step.abs() == 1))
            self.assertTrue(torch.all(step[entry["before_levels"] == 0] == 1) and torch.all(step[entry["before_levels"] == 15] == -1))

    def test_faulty_weights_change_only_at_faulty_cells(self):
        pattern, transitions = self.generate(ik.fault_spec("adjacent", probability=0.1), keep_transitions=True)
        layer, which = 6, "w2"
        scale, amax, denominator = self.source.scales(layer, which)
        clean = nv.decode_packed(self.source.packed(layer, which), scale, amax, denominator)
        faulty = ik.faulty_decoded(self.source, pattern, layer, which)
        for expert in range(EXPERTS):
            entry = transitions[ik.record_name(layer, which, expert)]
            changed = (clean[expert].reshape(-1) != faulty[expert].reshape(-1)).nonzero().flatten()
            flips = ((entry["before_levels"] == 7) & (entry["after_levels"] == 8)) | ((entry["before_levels"] == 8) & (entry["after_levels"] == 7))
            self.assertTrue(torch.equal(changed, entry["positions"][~flips]))
        gate_up = ik.faulty_decoded(self.source, pattern, layer, "w13")
        self.assertEqual(tuple(gate_up.shape), (EXPERTS, 8, 32))

    def test_device_mode_uses_the_ctt_model_unchanged(self):
        model = device_model("ctt_maxnvm2019", 16, read_noise_ua=1.76)
        pattern = self.generate(ik.fault_spec("device", model=model))
        self.assertEqual(pattern["fault_model"], model.to_dict())
        self.assertEqual(pattern["totals"]["down_per_level"][0], 0)
        self.assertEqual(pattern["totals"]["up_per_level"][15], 0)
        with self.assertRaises(ValueError):
            ik.fault_spec("device", model=device_model("ctt_maxnvm2019", 8))

    def test_checksum_storage_detects_changed_sources(self):
        pattern = self.generate(ik.fault_spec("adjacent", probability=0.3))
        name = pattern["record_order"][0]
        self.assertEqual(ik.materialize(self.source, pattern, name)["positions"].dtype, torch.int64)
        tampered = {**pattern, "records": {**pattern["records"], name: {**pattern["records"][name], "transitions_sha256": "0" * 64}}}
        with self.assertRaises(ValueError):
            ik.materialize(self.source, tampered, name)
        other = synthetic_source(seed=1)
        with self.assertRaises(ValueError):
            ik.materialize(other, pattern, name)

    def test_audit_passes_in_both_modes(self):
        for spec in (ik.fault_spec("adjacent", probability=0.05), ik.fault_spec("device", model=device_model("ctt_maxnvm2019", 16, read_noise_ua=1.29))):
            checks = audit_pattern(self.source, self.generate(spec))
            self.assertEqual(len(checks), 9)
            self.assertTrue(all(item["passed"] for item in checks.values()))


if __name__ == "__main__":
    unittest.main()
