"""Step 15d on the tiny model (CPU, .venv-inkling): the "faults reached the model" check, the positive-control
transforms, and every new scripts/hpc_inkling2.py stage (03c, 03d, 05a, 05, 06) plus hpc/07_collect_controls.py.
"""

import copy
import functools
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

try:
    from transformers import Inkling2LoopForCausalLM  # noqa: F401
    import peft  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

LAYERS = tuple(range(6))
REGIONS = {"all": LAYERS, "looped": (2, 3), "nonlooped": (0, 1, 4, 5)}


def scaled_code_source(model, layers, seed=0):
    """Tiny code source with outer denominator 1: expert weights ~0.06, so faults move the tiny model's logits
    (with the real 2688 they are ~2e-5 and vanish in float32 rounding; see tiny_code_source)."""
    from test_inkling2_sst2_lora import tiny_code_source

    return tiny_code_source(model, layers, seed, outer_denominator=1.0)


def _patched(test):
    """Shrink the 20-layer / 128-expert constants to the tiny model for the duration of a test."""
    from fault_lora.memory import inkling2_faults as ik

    for patcher in (mock.patch.object(ik, "FAULT_LAYERS", LAYERS), mock.patch.dict(ik.REGIONS, REGIONS)):
        patcher.start()
        test.addCleanup(patcher.stop)


@unittest.skipUnless(HAVE, "needs transformers >= 5.24 and peft (.venv-inkling)")
class ReachCheckTests(unittest.TestCase):
    def setUp(self):
        from fault_lora.memory import inkling2_faults as ik
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        _patched(self)
        self.ik = ik
        self.source = scaled_code_source(build_tiny_inkling2(seed=0), LAYERS)
        self.pattern = ik.generate_pattern(self.source, ik.fault_spec("adjacent", probability=0.2), seed=0, num_experts=4)

    def clean_model(self):
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        model = build_tiny_inkling2(seed=0)
        self.ik.write_expert_weights(model, self.source, LAYERS)
        return model

    def build(self, model):
        from fault_lora.evaluation import inkling2_hpc as H
        from fault_lora.evaluation import inkling2_reach as R

        expected = R.ExpectedChanges(self.source, dtype=torch.float32)
        change, _ = H.build_faulty_weights(model, self.source, self.pattern, on_entry=expected)
        return change, expected

    def test_faulty_model_passes_and_counts_match_an_independent_decode(self):
        from fault_lora.evaluation import inkling2_reach as R

        model = self.clean_model()
        change, expected = self.build(model)
        counts = {k: v["value_changes_after_cast"] for k, v in expected.counts.items()}
        for layer in LAYERS:                     # expected = elements whose decoded value changes (independent oracle)
            for which in self.ik.TENSORS:
                faulty = self.ik.faulty_decoded(self.source, self.pattern, layer, which, torch.float32)
                clean = R.clean_decoded(self.source, layer, which, torch.float32)
                self.assertEqual(int((faulty != clean).sum()), counts[R._key(layer, which)])
        reach = R.reach_check(model, self.source, counts, faults=R.pattern_faults_by_tensor(self.pattern))
        self.assertGreater(reach["differing_elements"], 0)
        self.assertEqual(reach["differing_elements"], reach["expected_value_changes"])
        self.assertTrue(reach["all_tensors_match"])
        self.assertEqual(reach["faults"], self.pattern["totals"]["faults"])
        self.assertEqual(reach["expected_value_changes"], change["all"]["value_changes"])   # float32: nothing lost in the cast
        self.assertGreater(reach["overall"]["relative_frobenius_error"], 0)
        self.assertIn("layers.0.mlp.experts.gate_up_proj", reach["tensors"]["layer00.w13"]["parameter"])
        R.require_reached(reach)

    def test_clean_model_passed_as_faulty_is_caught(self):
        from fault_lora.evaluation import inkling2_reach as R

        faulty = self.clean_model()
        _, expected = self.build(faulty)
        counts = {k: v["value_changes_after_cast"] for k, v in expected.counts.items()}
        reach = R.reach_check(self.clean_model(), self.source, counts)        # a clean model handed over as the faulty one
        self.assertEqual(reach["differing_elements"], 0)
        self.assertGreater(reach["expected_value_changes"], 0)
        self.assertFalse(reach["all_tensors_match"])
        with self.assertRaisesRegex(R.ReachCheckError, "0 live expert elements differ"):
            R.require_reached(reach)

    def test_faults_written_into_a_copy_are_caught(self):
        """The realistic failure: the build writes into another object than the one evaluated."""
        from fault_lora.evaluation import inkling2_reach as R

        evaluated = self.clean_model()
        _, expected = self.build(copy.deepcopy(evaluated))
        reach = R.reach_check(evaluated, self.source, {k: v["value_changes_after_cast"] for k, v in expected.counts.items()})
        with self.assertRaises(R.ReachCheckError):
            R.require_reached(reach)

    def test_unchanged_logits_with_changed_weights_are_caught(self):
        from fault_lora.evaluation import inkling2_reach as R

        reach = {"expected_value_changes": 5, "differing_elements": 5}
        with self.assertRaisesRegex(R.ReachCheckError, "logits .* unchanged"):
            R.require_reached(reach, {"prompts": 5, "max_abs_logit_diff": 0.0})
        R.require_reached(reach, {"prompts": 5, "max_abs_logit_diff": 1e-3})
        R.require_reached({"expected_value_changes": 0, "differing_elements": 0}, {"prompts": 5, "max_abs_logit_diff": 0.0})

    def test_probe_hidden_state_is_the_lm_head_input(self):
        from fault_lora.evaluation import inkling2_reach as R

        model = self.clean_model()
        seqs = [[5, 9, 12, 30], [7, 8], [40, 41, 42]]
        probe = R.forward_probe(model, seqs, torch.device("cpu"))
        self.assertEqual(tuple(probe["logits"].shape), (3, model.config.unpadded_vocab_size))
        # logits = final softcap(lm_head(last hidden state)): the captured state is exactly what lm_head saw
        # (same [1, 1, hidden] shape as in the forward pass, so the matmul is bit-identical)
        again = torch.stack([model.logit_softcap(model.lm_head(h.view(1, 1, -1)).float())[0, 0] for h in probe["hidden"]])
        self.assertTrue(torch.equal(again, probe["logits"]))
        same = R.compare_probe(probe, R.forward_probe(model, seqs, torch.device("cpu")))
        self.assertEqual(same["max_abs_logit_diff"], 0.0)
        self.assertTrue(all(abs(c - 1) < 1e-12 for c in same["hidden_cosine"]))
        self.build(model)
        moved = R.compare_probe(probe, R.forward_probe(model, seqs, torch.device("cpu")))
        self.assertGreater(moved["max_abs_logit_diff"], 0.0)
        self.assertLess(moved["hidden_cosine_min"], 1.0)


@unittest.skipUnless(HAVE, "needs transformers >= 5.24 and peft (.venv-inkling)")
class ControlTransformTests(unittest.TestCase):
    def setUp(self):
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        _patched(self)
        self.source = scaled_code_source(build_tiny_inkling2(seed=0), LAYERS)

    def test_random_codes_are_the_recorded_uniform_codes(self):
        from fault_lora.evaluation import inkling2_controls as C
        from fault_lora.memory import inkling2_faults as ik
        from fault_lora.memory import nvfp4_codes as nv

        a, b = C.TransformedSource(self.source, "random_codes", 0), C.TransformedSource(self.source, "random_codes", 0)
        other = C.TransformedSource(self.source, "random_codes", 1)
        counts = torch.zeros(16, dtype=torch.long)
        for layer in LAYERS:
            for which in ik.TENSORS:
                packed = a.packed(layer, which)
                self.assertEqual(packed.shape, self.source.packed(layer, which).shape)
                self.assertTrue(torch.equal(packed, b.packed(layer, which)))           # deterministic
                self.assertFalse(torch.equal(packed, other.packed(layer, which)))      # seed matters
                for expert in range(packed.shape[0]):                                  # each record = its own generator
                    rows, cols = nv.unpack(packed[expert]).shape
                    self.assertTrue(torch.equal(nv.unpack(packed[expert]), C.random_codes(rows, cols, 0, ik.record_name(layer, which, expert))))
                counts += torch.bincount(nv.unpack(packed).reshape(-1).long(), minlength=16)
                for got, want in zip(a.scales(layer, which), self.source.scales(layer, which)):
                    self.assertIs(got, want)                                           # scales untouched
        expected = counts.sum() / 16
        self.assertTrue(torch.all((counts - expected).abs() < 5 * expected.sqrt()), counts.tolist())

    def test_zero_codes_decode_to_positive_zero_and_reach_the_model(self):
        from fault_lora.evaluation import inkling2_controls as C
        from fault_lora.evaluation import inkling2_reach as R
        from fault_lora.memory import inkling2_faults as ik
        from fault_lora.memory import nvfp4_codes as nv
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        zero = C.TransformedSource(self.source, "zero_codes", 0)
        for layer in LAYERS:
            for which in ik.TENSORS:
                self.assertTrue(torch.all(nv.unpack(zero.packed(layer, which)) == C.ZERO_CODE))
                self.assertEqual(nv.CODE_TO_LEVEL[C.ZERO_CODE], nv.POS_ZERO_LEVEL)
        record = C.transform_record(self.source, zero, LAYERS, dtype=torch.float32)
        model = build_tiny_inkling2(seed=0)
        ik.write_expert_weights(model, self.source, LAYERS)
        ik.write_expert_weights(model, zero, LAYERS)
        for layer in LAYERS:
            for param in ik.expert_parameters(model, layer).values():
                self.assertTrue(torch.all(param.detach().view(torch.int32) == 0))      # +0 bit pattern, no -0
        reach = R.reach_check(model, self.source, {k: v["value_changes_after_cast"] for k, v in record["tensors"].items()})
        nonzero = sum(int((R.clean_decoded(self.source, l, w, torch.float32) != 0).sum()) for l in LAYERS for w in ik.TENSORS)
        self.assertEqual(reach["differing_elements"], nonzero)
        self.assertTrue(reach["all_tensors_match"])
        self.assertAlmostEqual(reach["overall"]["relative_frobenius_error"], 1.0)
        self.assertEqual(len(record["digest"]), 64)
        self.assertEqual(record, C.transform_record(self.source, C.TransformedSource(self.source, "zero_codes", 0), LAYERS, dtype=torch.float32))


@unittest.skipUnless(HAVE, "needs transformers >= 5.24 and peft (.venv-inkling)")
class Step15dStageSmokeTests(unittest.TestCase):
    """03a/03b, 03c, 03d, 05a, 05, 06 and 07 end to end on CPU, with the loaders of test_inkling2_hpc_smoke."""

    def setUp(self):
        import test_inkling2_hpc_smoke as smoke
        from fault_lora.evaluation import inkling2_controls as C

        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        smoke.StageSmokeTests.setUp(self)          # tiny model, fake sets/tokenizer/kernels, shrunk constants, CLI module
        self.source = scaled_code_source(build_tiny_inkling2(seed=0), LAYERS)   # the mocks read self.source at call time
        text = " ".join(["good", "bad", "film", "plot", "acting", "dull", "great", "story"] * 40)
        parquet = self.tmp / "wikitext.parquet"
        parquet.write_bytes(b"stand-in")
        for name, value in {"wikitext_path": lambda root, repo_cache="hf-cache": parquet,
                            "wikitext_text": lambda path: (text, {"repo": C.WIKITEXT_REPO, "revision": C.WIKITEXT_REVISION, "rows": 1}),
                            "PPL_CONTEXT": 16, "PPL_WINDOWS": 4}.items():
            patcher = mock.patch.object(C, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def read(self, *parts):
        return json.loads(self.base.joinpath(*parts).read_text())

    def test_step15d_stages(self):
        from fault_lora.evaluation import inkling2_controls as C
        from fault_lora.evaluation import inkling2_damage as D
        from fault_lora.evaluation import inkling2_hpc as H
        from fault_lora.evaluation import inkling2_hpc_tasks as T

        self.cli.main(["load-check"])
        self.cli.main(["clean"])
        grid = [0, 5, 10, 20]                       # p = 0.0009, 0.01, 0.05, 0.2 at seed 0
        for index in grid:
            self.cli.main(["pattern-task", "--index", str(index)])
            self.cli.main(["eval-task", "--index", str(index)])
            result = self.read("faults", T.task_name(T.task(index)), T.RESULT_FILE)
            self.assertTrue(result["reach"]["passed"])                                  # 03b now carries Task 1
            self.assertEqual(result["reach"]["differing_elements"], result["reach"]["expected_value_changes"])
            self.assertGreater(result["reach"]["differing_elements"], 0)
            self.assertEqual(result["reach"]["probe"]["prompts"], 5)
            self.assertGreater(result["reach"]["probe"]["max_abs_logit_diff"], 0)

        with self.assertRaisesRegex(SystemExit, "03b index 1"):
            self.cli.main(["reach-task", "--index", "1"])                                # 03c only checks finished 03b tasks
        self.cli.main(["reach-task", "--index", "10"])
        reach = self.read("faults", T.task_name(T.task(10)), D.REACH_FILE)
        self.assertTrue(reach["passed"] and reach["all_tensors_match"])
        self.assertEqual(reach["rescore_vs_03b"]["predictions_identical"], reach["rescore_vs_03b"]["examples"])
        self.assertEqual(reach["rescore_vs_03b"]["max_abs_margin_diff_vs_03b"], 0.0)

        real_build = H.build_faulty_weights                                               # 03c catches a build that misses the model
        with mock.patch.object(H, "build_faulty_weights", lambda model, *a, **k: real_build(copy.deepcopy(model), *a, **k)):
            with self.assertRaisesRegex(SystemExit, "DID NOT REACH"):
                self.cli.main(["reach-task", "--index", "20"])
        failed = self.read("faults", T.task_name(T.task(20)), D.REACH_FILE)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["differing_elements"], 0)
        self.assertGreater(failed["expected_value_changes"], 0)

        self.cli.main(["weight-stats"])
        stats = self.read("weight_stats", "weight_stats.json")
        frob = [stats["patterns"][T.task_name(T.task(i))]["overall"]["relative_frobenius_error"] for i in (5, 10, 20)]
        self.assertTrue(0 < frob[0] < frob[1] < frob[2], frob)
        self.assertEqual(set(stats["clean"]["by_layer"]), {str(l) for l in LAYERS})

        with self.assertRaisesRegex(SystemExit, "transform"):
            self.cli.main(["control-pattern-task", "--index", "2"])
        for index in C.pattern_control_indices():
            self.cli.main(["control-pattern-task", "--index", str(index)])
            record = self.read("patterns", C.control_name(C.control_task(index)), "record.json")
            self.assertTrue(record["audit_passed"])
        full = self.read("patterns", "adjacent-p1-all-seed0", "pattern.json")
        self.assertEqual(full["totals"]["faults"], full["totals"]["cells"])
        for index in range(len(C.control_grid())):
            self.cli.main(["control-task", "--index", str(index)])
            name = C.control_name(C.control_task(index))
            result = self.read("controls", name, T.RESULT_FILE)
            self.assertTrue(result["reach"]["passed"], name)
            self.assertEqual(result["reach"]["differing_elements"], result["reach"]["expected_value_changes"], name)
            for set_name in T.TEST_SETS:
                self.assertIsNotNone(result["margins_vs_clean"][set_name])
        transform = self.read("controls", "control-zero-codes-all-seed0", "transform.json")
        from fault_lora.memory import nvfp4_codes as nv

        not_plus_zero = sum(int((nv.unpack(self.source.packed(l, w)) != C.ZERO_CODE).sum()) for l in LAYERS for w in ("w13", "w2"))
        self.assertEqual(transform["totals"]["changed_codes"], not_plus_zero)
        self.assertTrue(all(t["code_counts"][C.ZERO_CODE] == t["codes"] for t in transform["tensors"].values()))

        with self.assertRaisesRegex(SystemExit, "setup-wikitext"):
            self.cli.main(["ppl-task", "--index", "0"])
        self.cli.main(["setup-wikitext"])
        for index in range(len(C.ppl_grid())):
            self.cli.main(["ppl-task", "--index", str(index)])
        clean = self.read("ppl", "clean", T.RESULT_FILE)
        self.assertEqual(clean["reach"]["differing_elements"], 0)
        self.assertEqual(clean["probe"]["max_abs_logit_diff"], 0.0)
        self.assertEqual(clean["probe"]["hidden_prompts"], 10)                           # fake validation set has 10 sentences
        self.assertEqual(clean["perplexity"]["predicted_tokens"], 4 * 15)
        zero = self.read("ppl", "control-zero-codes-all-seed0", T.RESULT_FILE)
        self.assertLess(zero["probe"]["hidden_cosine_min"], 1.0)

        spec = importlib.util.spec_from_file_location("collect_controls", ROOT / "hpc" / "07_collect_controls.py")
        collect = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collect)
        self.assertEqual(collect.main(["--results-dir", str(self.tmp)]), 0)
        table = self.read("summary", "controls_table.json")
        settings = {r["setting"]: r for r in table["rows"]}
        self.assertIn("clean", settings)
        self.assertEqual(settings["adjacent-p0.05-all"]["reach_all_match"], True)
        self.assertEqual(settings["adjacent-p0.2-all"]["reach_all_match"], False)          # the deliberately failed 03c run
        self.assertIsNotNone(settings["adjacent-p0.2-all"]["ppl_wikitext2"])
        self.assertIsNotNone(settings["control-random-codes-all-seed0"]["hidden_cosine_mean"])
        self.assertEqual(table["missing_margins"], [])
