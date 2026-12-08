"""Step 15c: CPU smoke run of every scripts/hpc_inkling2.py stage on the tiny model (no checkpoint, no GPU).

Only the loaders are replaced (model, tokenizer, sets, code source, GPU check) and the 20-layer / 128-expert
constants are shrunk to the tiny model's 6 layers / 4 experts. Needs transformers >= 5.24 and peft (.venv-inkling).
"""

from contextlib import ExitStack
import functools
import importlib.util
import json
import os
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

try:
    from transformers import Inkling2LoopForCausalLM  # noqa: F401
    import peft  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


class WordTokenizer:
    """Deterministic word-level stand-in (ids 10-249) with the two methods the prompts use."""

    pad_token_id = 0

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.setdefault(word, 10 + len(self.vocab) % 240) for word in text.split()]

    def apply_chat_template(self, messages, tokenize=False, reasoning_effort=None):
        assert reasoning_effort == "none" and not tokenize
        return "".join(f"<{m['role']}> {m['content']} " for m in messages)


def fake_sets(seed=0):
    g = torch.Generator().manual_seed(seed)
    words = ["good", "bad", "fine", "dull", "great", "awful", "warm", "flat", "bright", "slow"]

    def make(n):
        sentences = [" ".join(words[i] for i in torch.randint(0, 10, (5,), generator=g).tolist()) for _ in range(n)]
        return sentences, [int(x) for x in torch.randint(0, 2, (n,), generator=g)]

    from fault_lora.evaluation import inkling2_hpc_tasks as T

    datasets = {"selection": make(20), "prompt-selection-500": make(12), T.TEST_SETS[0]: make(10), T.TEST_SETS[1]: make(9)}
    return {"datasets": datasets, "demonstrations": [("good film", 1), ("bad film", 0), ("dull", 0), ("great", 1)],
            "demonstration_rows": [1, 2, 3, 4], "lora_train": make(40), "hashes": {k: "h" for k in datasets}}


@unittest.skipUnless(HAVE, "needs transformers >= 5.24 and peft (.venv-inkling)")
class StageSmokeTests(unittest.TestCase):
    def setUp(self):
        from fault_lora.evaluation import inkling2_hpc as H
        from fault_lora.memory import inkling2_faults as ik
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2
        from test_inkling2_sst2_lora import tiny_code_source

        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        layers = tuple(range(6))
        probe = build_tiny_inkling2(seed=0)
        self.source = tiny_code_source(probe, layers, outer_denominator=1.0)   # Step 15d: faults must move the logits
        self.tokenizer = WordTokenizer()
        self.sets = fake_sets()
        self.corrupt = False

        def load_model(snapshot, device):
            model = build_tiny_inkling2(seed=0)
            ik.write_expert_weights(model, self.source, layers)       # what transformers' dequantization would give
            if self.corrupt:
                with torch.no_grad():
                    ik.expert_parameters(model, 3)["w2"][1, 0, 0] += 1.0
            model.eval()
            model.requires_grad_(False)
            return model, 0.0

        stack = ExitStack()
        self.addCleanup(stack.close)
        from test_inkling2_kernels import make_fake_kernel_cache

        kernels_cache = make_fake_kernel_cache(self.tmp / "kernels-cache")      # every job now checks the pinned kernels
        stack.enter_context(mock.patch.dict(os.environ, {"RESULTS_DIR": str(self.tmp), "INKLING2_IGNORE_GATE": "1",
                                                         "KERNELS_CACHE": str(kernels_cache)}))
        for name, value in {"require_gpu": lambda *a, **k: torch.device("cpu"), "load_model": load_model,
                            "load_tokenizer": lambda snapshot: self.tokenizer, "load_sets": lambda *a: self.sets,
                            "code_source": lambda snapshot, stack: self.source}.items():
            stack.enter_context(mock.patch.object(H, name, value))
        stack.enter_context(mock.patch.object(ik, "FAULT_LAYERS", layers))
        stack.enter_context(mock.patch.dict(ik.REGIONS, {"all": layers, "looped": (2, 3), "nonlooped": (0, 1, 4, 5)}))
        real_generate = ik.generate_pattern

        def generate(*args, **kwargs):
            kwargs.setdefault("num_experts", 4)
            return real_generate(*args, **kwargs)
        stack.enter_context(mock.patch.object(ik, "generate_pattern", functools.wraps(real_generate)(generate)))
        H.write_json(self.tmp / "inkling2" / "setup" / "setup.json", {"snapshot": str(self.tmp / "snapshot"), "model_files": {}})
        spec = importlib.util.spec_from_file_location("hpc_inkling2", ROOT / "scripts" / "hpc_inkling2.py")
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)
        self.base = self.tmp / "inkling2"

    def test_all_stages(self):
        from fault_lora.evaluation import inkling2_hpc_tasks as T

        self.cli.main(["load-check"])
        check = json.loads((self.base / "load_check" / "load_check.json").read_text())
        self.assertTrue(check["passed"])
        self.assertEqual(check["logits"]["prompts"], 20)
        self.assertEqual(check["logits"]["max_abs_diff"], 0.0)
        self.assertEqual(len(check["expert_tensors"]), 12)
        self.assertIn("packages", check["run_record"])
        self.assertTrue(check["run_record"]["kernels"]["ok"])

        self.cli.main(["clean"])
        choice = json.loads((self.base / "clean" / "prompt_choice.json").read_text())
        self.assertIn(choice["prompt_format"], ("raw", "chat"))
        candidates = choice["candidates"]
        best = max(candidates, key=lambda f: (candidates[f]["accuracy"], -candidates[f]["prompt_tokens_mean"]))
        self.assertEqual(choice["prompt_format"], best)
        clean = json.loads((self.base / "clean" / "clean_eval.json").read_text())
        for name in T.TEST_SETS:
            margins = json.loads((self.base / "clean" / f"margins_{name}.json").read_text())
            self.assertEqual(len(margins["margins"]), len(self.sets["datasets"][name][1]))
            self.assertAlmostEqual(clean["accuracy"][name], sum(p == y for p, y in zip(margins["predictions"], margins["labels"])) / len(margins["labels"]))
        gate = json.loads((self.base / "clean" / "gate.json").read_text())
        self.assertEqual(gate["passed"], gate["accuracy"] >= 0.80)

        for option, steps in (("A", 4), ("B", 3)):
            self.cli.main(["benchmark", "--option", option, "--steps", str(steps), "--batch-size", "2"])
            bench = json.loads((self.base / "clean" / f"benchmark_{option}.json").read_text())
            self.assertEqual(len(bench["step_seconds"]), steps)
            self.assertEqual(bench["adapter_parameters"]["experts"] > 0, option == "B")

        for index in (0, 25, 45, 50):                  # adjacent all, device all, looped, nonlooped
            self.cli.main(["fault-task", "--index", str(index)])
            t = T.task(index)
            result = json.loads((self.base / "faults" / T.task_name(t) / T.RESULT_FILE).read_text())
            pattern = json.loads((self.base / "faults" / T.task_name(t) / "pattern.json").read_text())
            self.assertTrue(result["audit_passed"])
            self.assertEqual(result["fault_change"]["all"]["faults"], pattern["totals"]["faults"])
            self.assertEqual(result["fault_change"]["all"]["zero_sign_flips"], pattern["totals"]["zero_sign_flips"])
            regions = {"all", *("looped" if layer in (2, 3) else "nonlooped" for layer in pattern["layers"])}
            self.assertEqual(set(result["fault_change"]), regions)
            self.assertEqual(result["run_record"]["pattern_checksums"]["digest"], result["pattern_digest"])
            self.assertEqual(result["run_record"]["seeds"]["pattern_seed"], t["seed"])
        looped = json.loads((self.base / "faults" / T.task_name(T.task(45)) / "pattern.json").read_text())
        self.assertEqual(looped["layers"], [2, 3])
        before = (self.base / "faults" / T.task_name(T.task(0)) / T.RESULT_FILE).read_text()
        self.cli.main(["fault-task", "--index", "0"])               # finished task is skipped, not redone
        self.assertEqual((self.base / "faults" / T.task_name(T.task(0)) / T.RESULT_FILE).read_text(), before)
        summary, table, count = T.collect(self.tmp, partial=True)
        self.assertEqual(count, 4)
        self.assertEqual(len(summary["incomplete"]), 11)
        with self.assertRaises(T.IncompleteSettings):
            T.collect(self.tmp)

    def test_split_pipeline_03a_03b_04(self):
        """03a (pattern-task) -> 03b (eval-task) -> 04 on CPU; 03b refuses missing or corrupted records; same numbers as 03."""
        from fault_lora.evaluation import inkling2_hpc as H
        from fault_lora.evaluation import inkling2_hpc_patterns as P
        from fault_lora.evaluation import inkling2_hpc_tasks as T

        self.cli.main(["load-check"])
        self.cli.main(["clean"])
        gpu_calls = []
        with mock.patch.object(H, "require_gpu", lambda *a, **k: gpu_calls.append(1) or torch.device("cpu")):
            with self.assertRaisesRegex(P.PatternRecordError, "03a_patterns"):
                self.cli.main(["eval-task", "--index", "0"])
        self.assertEqual(gpu_calls, [], "03b must refuse before touching the GPU")
        self.assertFalse((self.base / "faults" / T.task_name(T.task(0))).exists())

        indices = [0, 1, 2, 3, 4, 25, 45, 50]          # one complete setting (p = 0.0009, seeds 0-4), CTT, looped, nonlooped
        for index in indices:
            self.cli.main(["pattern-task", "--index", str(index)])
            out = P.pattern_dir(self.base, T.task(index))
            record = json.loads((out / P.RECORD_FILE).read_text())
            self.assertTrue(record["audit_passed"])
            self.assertEqual(len(record["audit_checks"]), 9)
            self.assertEqual(set(record["layer_checksums"]), {str(l) for l in record["layers"]})
            self.assertEqual(record["pattern_json_sha256"], H.sha256_file(out / P.PATTERN_FILE))
            self.assertIsNone(record["run_record"]["gpu"])
            self.assertEqual(record["expert_decode"]["variant"], "sources_cast_to_param_dtype")         # pattern record names the decode
            self.assertEqual(record["run_record"]["expert_decode"]["variant"], "sources_cast_to_param_dtype")
        record_text = (P.pattern_dir(self.base, T.task(0)) / P.RECORD_FILE).read_text()
        self.cli.main(["pattern-task", "--index", "0"])              # finished 03a task is skipped
        self.assertEqual((P.pattern_dir(self.base, T.task(0)) / P.RECORD_FILE).read_text(), record_text)

        gpu_calls = []
        with mock.patch.object(H, "require_gpu", lambda *a, **k: gpu_calls.append(1) or torch.device("cpu")):
            with self.assertRaisesRegex(SystemExit, "use the same --decode"):          # 03a audited with the default decode
                self.cli.main(["eval-task", "--index", "0", "--decode", "fp32_scales"])
        self.assertEqual(gpu_calls, [])
        for index in indices:
            self.cli.main(["eval-task", "--index", str(index)])
            t = T.task(index)
            out = self.base / "faults" / T.task_name(t)
            result = json.loads((out / T.RESULT_FILE).read_text())
            record = json.loads((P.pattern_dir(self.base, t) / P.RECORD_FILE).read_text())
            self.assertEqual(result["pipeline"], "03a+03b")
            self.assertEqual(result["expert_decode"]["variant"], "sources_cast_to_param_dtype")
            self.assertEqual(result["pattern_record_expert_decode"], "sources_cast_to_param_dtype")
            self.assertEqual(result["pattern_digest"], record["pattern_digest"])
            self.assertEqual(result["pattern_record"]["layer_checksums"], record["layer_checksums"])
            self.assertEqual(result["pattern_record"]["layers_verified"], len(record["layers"]))
            self.assertEqual(result["fault_change"]["all"]["faults"], record["pattern_totals"]["faults"])
            self.assertFalse((out / "pattern.json").exists() or (out / "audit.json").exists())
            self.assertEqual({p.name for p in out.glob("margins_*.json")}, {f"margins_{n}.json" for n in T.TEST_SETS})

        # corrupted fake record: one layer checksum changed -> 03b refuses, writes nothing
        self.cli.main(["pattern-task", "--index", "30"])
        path = P.pattern_dir(self.base, T.task(30)) / P.RECORD_FILE
        record = json.loads(path.read_text())
        record["layer_checksums"]["3"] = "0" * 64
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(P.PatternRecordError, r"checksum mismatch \[3\]"):
            self.cli.main(["eval-task", "--index", "30"])
        self.assertFalse((self.base / "faults" / T.task_name(T.task(30)) / T.RESULT_FILE).exists())

        # 04: the complete setting is summarized; the collector script runs; a record changed after 03b is refused
        summary, _, count = T.collect(self.tmp, partial=True)
        self.assertEqual(count, len(indices))
        row = next(r for r in summary["settings"] if r["label"] == "adjacent-p0.0009-all")
        self.assertEqual((row["status"], row["seeds"]), ("complete", [0, 1, 2, 3, 4]))
        spec = importlib.util.spec_from_file_location("collect04", ROOT / "hpc" / "04_collect.py")
        collect04 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collect04)
        self.assertEqual(collect04.main(["--results-dir", str(self.tmp), "--partial"]), 0)
        self.assertEqual(collect04.main(["--results-dir", str(self.tmp)]), 2)          # 10 settings incomplete
        self.assertTrue((self.base / "summary" / "summary.md").exists())
        tasks_csv = (self.base / "summary" / "tasks.csv").read_text()
        self.assertEqual(tasks_csv.count("03a+03b"), len(indices))
        path = P.pattern_dir(self.base, T.task(45)) / P.RECORD_FILE
        record = json.loads(path.read_text())
        path.write_text(json.dumps(dict(record, pattern_digest="f" * 64)))
        self.assertEqual(collect04.main(["--results-dir", str(self.tmp), "--partial"]), 2)

        # the deprecated single job gives the same accuracies, faults and changes for the same task
        other = self.tmp / "old"
        for stage in ("setup", "load_check", "clean"):
            shutil.copytree(self.base / stage, other / "inkling2" / stage)
        with mock.patch.dict(os.environ, {"RESULTS_DIR": str(other)}):
            self.cli.main(["fault-task", "--index", "50"])
        old = json.loads((other / "inkling2" / "faults" / T.task_name(T.task(50)) / T.RESULT_FILE).read_text())
        new = json.loads((self.base / "faults" / T.task_name(T.task(50)) / T.RESULT_FILE).read_text())
        for key in ("accuracy", "pattern_digest", "fault_change", "pattern_totals", "pattern_json_sha256"):
            self.assertEqual(old[key], new[key], key)

    def test_load_check_stops_on_disagreement(self):
        self.corrupt = True
        with self.assertRaises(SystemExit) as raised:
            self.cli.main(["load-check"])
        self.assertIn("LOAD CHECK FAILED", str(raised.exception))
        self.assertIn("layer03.w2", str(raised.exception))
        self.assertFalse(json.loads((self.base / "load_check" / "load_check.json").read_text())["passed"])
        with self.assertRaises(SystemExit):
            self.cli.main(["clean"])

    def test_later_stages_refuse_below_gate(self):
        from fault_lora.evaluation import inkling2_hpc as H

        H.write_json(self.base / "load_check" / "load_check.json", {"passed": True})
        H.write_json(self.base / "clean" / "gate.json", {"passed": False, "accuracy": 0.5})
        with mock.patch.dict(os.environ, {"INKLING2_IGNORE_GATE": "0"}):
            for argv in (["benchmark", "--option", "A", "--steps", "1"], ["fault-task", "--index", "0"]):
                with self.assertRaises(RuntimeError) as raised:
                    self.cli.main(argv)
                self.assertIn("later stages are stopped", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
