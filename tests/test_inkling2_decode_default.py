"""Step 15c-fix: the default NVFP4 decode matches transformers' from_pretrained; the old decode only behind a flag;
fault injection still acts on the 4-bit codes before decoding.

Uses the tiny Inkling2Loop checkpoint with NVFP4 experts in the original checkpoint format, loaded by the real
transformers from_pretrained path (CPU).
"""

from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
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

from fault_lora.memory import inkling2_faults as ik  # noqa: E402
from fault_lora.memory import nvfp4_codes as nv  # noqa: E402

try:
    from transformers import Inkling2LoopForCausalLM
    HAVE_TRANSFORMERS = True
except ImportError:
    HAVE_TRANSFORMERS = False

LAYERS = tuple(range(6))


def bits(t):
    return t.contiguous().view(torch.int16)


def old_formula(source, layer, which):
    """The pre-15c-fix arithmetic written out independently: float32 (E2M1 * fp32 block scale) * (fp32 amax / fp32 den)."""
    scale, amax, den = source.scales(layer, which)
    codes = nv.unpack(source.packed(layer, which)).long()
    values = torch.tensor(nv.E2M1_VALUES, dtype=torch.float32)[codes]
    e, r, c = values.shape
    values = values.view(e, r, c // nv.BLOCK, nv.BLOCK) * scale.float()[..., None]
    values = values * (amax.float() / den.float())[:, None, None, None]
    out = values.reshape(e, r, c).to(torch.bfloat16)
    return nv.deinterleave_gate_up(out) if which == "w13" else out


class DecodeVariantTests(unittest.TestCase):
    def test_default_is_the_transformers_variant(self):
        self.assertEqual(nv.DEFAULT_DECODE, "sources_cast_to_param_dtype")
        self.assertEqual(nv.decode_record()["variant"], "sources_cast_to_param_dtype")
        self.assertTrue(nv.decode_record()["default"])
        self.assertFalse(nv.decode_record(nv.DECODE_FP32_SCALES)["default"])
        with self.assertRaises(ValueError):
            nv.check_decode("something_else")

    def test_fault_injection_acts_on_codes_before_decoding(self):
        """faulty_packed has no decode input; for both decodes the faulty weight is decode(faulty codes), and decoded
        values change only where a code changed."""
        from test_inkling2_faults import synthetic_source

        source = synthetic_source(layers=(0, 6))
        pattern = ik.generate_pattern(source, ik.fault_spec("adjacent", probability=0.2), seed=5, region="all",
                                      layers=(0, 6), num_experts=3)
        for layer in (0, 6):
            for which in ik.TENSORS:
                packed = ik.faulty_packed(source, pattern, layer, which)
                code_changed = nv.unpack(packed) != nv.unpack(source.packed(layer, which))
                self.assertGreater(int(code_changed.sum()), 0)
                scale, amax, den = source.scales(layer, which)
                for decode in nv.DECODE_VARIANTS:
                    with self.subTest(layer=layer, which=which, decode=decode):
                        faulty = ik.faulty_decoded(source, pattern, layer, which, decode=decode)
                        direct = nv.decode_packed(packed, scale, amax, den, decode=decode)
                        direct = nv.deinterleave_gate_up(direct) if which == "w13" else direct
                        self.assertTrue(torch.equal(bits(faulty), bits(direct)))
                        clean = nv.decode_packed(source.packed(layer, which), scale, amax, den, decode=decode)
                        value_changed = bits(nv.decode_packed(packed, scale, amax, den, decode=decode)) != bits(clean)
                        self.assertFalse(bool((value_changed & ~code_changed).any()))
                        self.assertTrue(bool((value_changed == code_changed).float().mean() > 0.9))


@unittest.skipUnless(HAVE_TRANSFORMERS, "needs transformers >= 5.24 (.venv-inkling)")
class TinyCheckpointDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_inkling2_decode_diag import write_tiny_nvfp4_checkpoint

        cls.tmp = Path(tempfile.mkdtemp())
        cls.source = write_tiny_nvfp4_checkpoint(cls.tmp / "snapshot", LAYERS)
        cls.model = Inkling2LoopForCausalLM.from_pretrained(cls.tmp / "snapshot", dtype=torch.bfloat16).eval()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def runtime(self):
        return {(layer, which): p.detach().clone() for layer in LAYERS for which, p in ik.expert_parameters(self.model, layer).items()}

    def test_default_decode_is_bit_identical_to_from_pretrained(self):
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        runtime = self.runtime()
        ours = build_tiny_inkling2(seed=1).to(torch.bfloat16)
        ik.write_expert_weights(ours, self.source, LAYERS)                     # default decode, as every stage uses
        for (layer, which), theirs in runtime.items():
            with self.subTest(layer=layer, which=which):
                self.assertTrue(torch.equal(bits(ik.expert_parameters(ours, layer)[which].detach()), bits(theirs)))

    def test_flag_reproduces_the_old_decode(self):
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        runtime = self.runtime()
        old = build_tiny_inkling2(seed=1).to(torch.bfloat16)
        ik.write_expert_weights(old, self.source, LAYERS, decode=nv.DECODE_FP32_SCALES)
        differs = 0
        for (layer, which), theirs in runtime.items():
            value = ik.expert_parameters(old, layer)[which].detach()
            self.assertTrue(torch.equal(bits(value), bits(old_formula(self.source, layer, which))))
            differs += int((bits(value) != bits(theirs)).sum())
        self.assertGreater(differs, 0)                 # the old decode is not what from_pretrained produces

    def test_load_check_stage_passes_by_default_and_fails_with_the_old_decode(self):
        from fault_lora.evaluation import inkling2_hpc as H
        from test_inkling2_hpc_smoke import WordTokenizer, fake_sets

        snapshot = self.tmp / "snapshot"

        def load_model(path, device):
            model = Inkling2LoopForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
            model.eval()
            model.requires_grad_(False)
            return model, 0.0

        sets = fake_sets()
        spec = importlib.util.spec_from_file_location("hpc_inkling2", ROOT / "scripts" / "hpc_inkling2.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        results = self.tmp / "results"
        patches = {"require_kernels": lambda: {}, "kernels_record": lambda stage: {"stage": stage},
                   "require_gpu": lambda *a, **k: torch.device("cpu"), "load_setup": lambda: {"snapshot": str(snapshot)},
                   "checkpoint_inputs": lambda setup, rehash=False: {"files_sha256": {}}, "load_model": load_model,
                   "load_tokenizer": lambda path: WordTokenizer(), "load_sets": lambda *a: sets,
                   "code_source": lambda path, stack: self.source, "sha256_file": lambda path: "0" * 64}
        with ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(H, name, value))
            stack.enter_context(mock.patch.object(ik, "FAULT_LAYERS", LAYERS))
            stack.enter_context(mock.patch.dict("os.environ", {"RESULTS_DIR": str(results)}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            cli.main(["load-check"])
            check = json.loads((results / "inkling2" / "load_check" / "load_check.json").read_text())
            self.assertTrue(check["passed"])
            self.assertTrue(check["expert_tensors_bit_identical"])
            self.assertEqual(check["logits"]["max_abs_diff"], 0.0)
            self.assertEqual(check["expert_decode"]["variant"], nv.DEFAULT_DECODE)
            self.assertEqual(check["run_record"]["expert_decode"]["variant"], nv.DEFAULT_DECODE)
            with self.assertRaises(SystemExit) as failed:
                cli.main(["load-check", "--decode", nv.DECODE_FP32_SCALES])
            self.assertIn("LOAD CHECK FAILED", str(failed.exception))
            check = json.loads((results / "inkling2" / "load_check" / "load_check.json").read_text())
            self.assertFalse(check["expert_tensors_bit_identical"])
            self.assertEqual(check["run_record"]["expert_decode"]["variant"], nv.DECODE_FP32_SCALES)


if __name__ == "__main__":
    unittest.main()
