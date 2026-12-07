"""Step 15c split: 03a pattern records and their verification in 03b (synthetic codes, no model, no GPU)."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

from fault_lora.evaluation import inkling2_hpc as H  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_patterns as P  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_tasks as T  # noqa: E402
from fault_lora.memory import inkling2_faults as ik  # noqa: E402
from test_inkling2_faults import EXPERTS, synthetic_source  # noqa: E402

LAYERS = (0, 1, 2)
REGIONS = {"all": LAYERS, "looped": (1,), "nonlooped": (0, 2)}


def write_record(base, t, pattern):
    """What cmd_pattern_task writes (audit omitted: marked passed)."""
    out = P.pattern_dir(base, t)
    H.write_json(out / P.PATTERN_FILE, pattern)
    record = {"task": t, "layer_checksums": P.layer_checksums(pattern), "pattern_digest": H.pattern_digest(pattern),
              "pattern_json_sha256": H.sha256_file(out / P.PATTERN_FILE), "audit_passed": True,
              "run_record": {"utc": "now", "inputs": {"files_sha256": {"w": "abc"}}}}
    H.write_json(out / P.RECORD_FILE, record)
    return record


class PatternRecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        for patch in (mock.patch.object(ik, "FAULT_LAYERS", LAYERS), mock.patch.dict(ik.REGIONS, REGIONS)):
            patch.start()
            self.addCleanup(patch.stop)
        self.source = synthetic_source(LAYERS)
        self.t = T.task(20)                                    # adjacent p = 0.2, region all, seed 0
        self.pattern = self.generate(self.source, self.t)
        self.record = write_record(self.tmp, self.t, self.pattern)

    @staticmethod
    def generate(source, t):
        return ik.generate_pattern(source, P.task_fault_spec(t), seed=t["seed"], region=t["region"], num_experts=EXPERTS)

    def rebuild(self, pattern, expected):
        verifier = P.RegeneratedLayerChecksums(pattern, expected)
        for layer in pattern["layers"]:
            for which in ik.TENSORS:
                ik.faulty_packed(self.source, pattern, layer, which, on_entry=verifier)
        return verifier.verify()

    def edit_record(self, **changes):
        path = P.pattern_dir(self.tmp, self.t) / P.RECORD_FILE
        record = json.loads(path.read_text())
        record.update(changes)
        path.write_text(json.dumps(record))

    def test_layer_checksums(self):
        checksums = P.layer_checksums(self.pattern)
        self.assertEqual(set(checksums), {"0", "1", "2"})
        self.assertEqual(checksums, P.layer_checksums(self.generate(self.source, self.t)))
        other = self.generate(self.source, T.task(21))           # seed 1
        self.assertTrue(all(checksums[k] != v for k, v in P.layer_checksums(other).items()))
        looped = self.generate(self.source, T.task(45))          # p = 0.05 looped: layer 1 only
        self.assertEqual(set(P.layer_checksums(looped)), {"1"})

    def test_valid_record_verifies_and_regenerates(self):
        pattern, record = P.verify_pattern_record(self.tmp, self.t, checkpoint_files_sha256={"w": "abc"})
        self.assertEqual(pattern, self.pattern)
        self.assertEqual(self.rebuild(pattern, record["layer_checksums"]), record["layer_checksums"])

    def test_refuses_missing_record(self):
        with self.assertRaises(P.PatternRecordError) as raised:
            P.verify_pattern_record(self.tmp, T.task(0))
        self.assertIn("03a_patterns", str(raised.exception))
        (P.pattern_dir(self.tmp, self.t) / P.PATTERN_FILE).unlink()
        with self.assertRaises(P.PatternRecordError):
            P.verify_pattern_record(self.tmp, self.t)

    def test_refuses_corrupted_layer_checksum(self):
        checksums = dict(self.record["layer_checksums"], **{"1": "0" * 64})
        self.edit_record(layer_checksums=checksums)
        with self.assertRaisesRegex(P.PatternRecordError, r"checksum mismatch \[1\]"):
            P.verify_pattern_record(self.tmp, self.t)

    def test_refuses_missing_layer_checksum(self):
        self.edit_record(layer_checksums={k: v for k, v in self.record["layer_checksums"].items() if k != "2"})
        with self.assertRaisesRegex(P.PatternRecordError, r"unexpected \[2\]"):
            P.verify_pattern_record(self.tmp, self.t)

    def test_refuses_other_problems(self):
        cases = {"task": {"task": T.task(21)}, "audit": {"audit_passed": False}, "sha": {"pattern_json_sha256": "f" * 64},
                 "digest": {"pattern_digest": "e" * 64}, "empty": {"layer_checksums": {}}}
        for label, change in cases.items():
            with self.subTest(label):
                write_record(self.tmp, self.t, self.pattern)
                self.edit_record(**change)
                with self.assertRaises(P.PatternRecordError):
                    P.verify_pattern_record(self.tmp, self.t)
        write_record(self.tmp, self.t, self.pattern)
        with self.assertRaisesRegex(P.PatternRecordError, "different checkpoint"):
            P.verify_pattern_record(self.tmp, self.t, checkpoint_files_sha256={"w": "other"})

    def test_refuses_tampered_pattern_json(self):
        path = P.pattern_dir(self.tmp, self.t) / P.PATTERN_FILE
        pattern = json.loads(path.read_text())
        pattern["records"][pattern["record_order"][0]]["faults"] += 1
        path.write_text(json.dumps(pattern))
        with self.assertRaisesRegex(P.PatternRecordError, "SHA-256 differs"):
            P.verify_pattern_record(self.tmp, self.t)

    def test_regeneration_mismatch_stops_at_the_layer(self):
        expected = dict(self.record["layer_checksums"], **{"1": "0" * 64})
        verifier = P.RegeneratedLayerChecksums(self.pattern, expected)
        for which in ik.TENSORS:
            ik.faulty_packed(self.source, self.pattern, 0, which, on_entry=verifier)      # layer 0 matches
        with self.assertRaisesRegex(P.PatternRecordError, "Layer 1"):
            for which in ik.TENSORS:
                ik.faulty_packed(self.source, self.pattern, 1, which, on_entry=verifier)
        incomplete = P.RegeneratedLayerChecksums(self.pattern, self.record["layer_checksums"])
        ik.faulty_packed(self.source, self.pattern, 0, "w13", on_entry=incomplete)
        with self.assertRaisesRegex(P.PatternRecordError, r"missing \[0, 1, 2\]"):
            incomplete.verify()

    def test_consistent_fake_record_from_other_codes_is_refused_on_regeneration(self):
        """A self-consistent record + pattern.json made from different codes passes the file checks, not regeneration."""
        fake = self.generate(synthetic_source(LAYERS, seed=1), self.t)
        record = write_record(self.tmp, self.t, fake)
        pattern, _ = P.verify_pattern_record(self.tmp, self.t)
        with self.assertRaisesRegex(ValueError, "different source codes"):
            self.rebuild(pattern, record["layer_checksums"])

    def test_consistent_fake_record_with_altered_transitions_is_refused(self):
        fake = json.loads(json.dumps(self.pattern))
        fake["records"][ik.record_name(2, "w2", 1)]["transitions_sha256"] = "a" * 64
        record = write_record(self.tmp, self.t, fake)
        pattern, _ = P.verify_pattern_record(self.tmp, self.t)
        with self.assertRaisesRegex(ValueError, "regenerated transitions differ"):
            self.rebuild(pattern, record["layer_checksums"])

    def test_build_faulty_weights_passes_entries_to_the_extra_hook(self):
        seen = []
        model = mock.Mock()
        with mock.patch.object(ik, "write_expert_weights", lambda m, s, layers, p, on_entry, **kw: [
                on_entry(layer, w, e, ik.materialize(s, p, ik.record_name(layer, w, e)))
                for layer in layers for w in ik.TENSORS for e in range(EXPERTS)]):
            summary, _ = H.build_faulty_weights(model, self.source, self.pattern, on_entry=lambda *a: seen.append(a[:3]))
        self.assertEqual(len(seen), len(self.pattern["record_order"]))
        self.assertEqual(summary["all"]["faults"], self.pattern["totals"]["faults"])


class CollectorCheckTests(unittest.TestCase):
    def test_03b_result_must_match_its_record(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        t = T.task(3)
        result = {"task": t, "pipeline": T.SPLIT_PIPELINE, "pattern_digest": "d" * 64}
        with self.assertRaisesRegex(ValueError, "missing"):
            T.check_pattern_records(tmp, [result])
        path = tmp / T.PATTERNS_DIR / T.task_name(t) / T.PATTERN_RECORD_FILE
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"pattern_digest": "d" * 64, "audit_passed": True}))
        T.check_pattern_records(tmp, [result])
        self.assertEqual(T.pattern_records(tmp), [T.task_name(t)])
        path.write_text(json.dumps({"pattern_digest": "c" * 64, "audit_passed": True}))
        with self.assertRaisesRegex(ValueError, "differs"):
            T.check_pattern_records(tmp, [result])
        T.check_pattern_records(tmp, [dict(result, pipeline="03 (deprecated single job)")])     # old results: no record


if __name__ == "__main__":
    unittest.main()
