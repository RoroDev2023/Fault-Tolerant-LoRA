"""Step 15c-fix: variant comparison logic of the decode diagnostic, and the whole diagnostic on the tiny model (CPU).

The end-to-end test writes a tiny Inkling2Loop checkpoint whose experts are NVFP4 tensors in the original checkpoint
format, so transformers' own from_pretrained conversion runs under LoaderTrace exactly as on the real checkpoint.
"""

from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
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

from fault_lora.evaluation import inkling2_decode_diag as D  # noqa: E402
from fault_lora.memory import nvfp4_codes as nv  # noqa: E402

try:
    from transformers import Inkling2LoopForCausalLM  # noqa: F401
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts  # noqa: F401
    HAVE_TRANSFORMERS = True
except ImportError:
    HAVE_TRANSFORMERS = False

# variants that need transformers' op; the rest are pure torch
TRANSFORMERS_VARIANTS = {"transformers_op_on_checkpoint"}


def fake_inputs(experts=4, rows=32, columns=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (experts, rows, columns // 2), generator=g, dtype=torch.uint8)
    scale = (torch.rand(experts, rows, columns // nv.BLOCK, generator=g) * 0.02 + 0.01).to(torch.float8_e4m3fn)
    amax = torch.rand(experts, generator=g) * 3 + 1          # not representable in bf16, so casts matter
    return packed, scale, amax, torch.tensor([2688.0])


def math_names():
    return [n for n in D.MATH_VARIANTS if HAVE_TRANSFORMERS or n not in TRANSFORMERS_VARIANTS]


def runtime_from(inputs, math, layout):
    return D.apply_layout(layout, D.decode_variant(math, *inputs, torch.bfloat16))


class VariantComparisonTests(unittest.TestCase):
    def test_planted_variant_is_reported_bit_identical(self):
        """Fake runtime tensor = a chosen variant -> that variant is bit-identical and the closest is bit-identical."""
        for which, shape in (("w13", (4, 32, 32)), ("w2", (4, 16, 32))):
            inputs = fake_inputs(*shape)
            for math in math_names():
                for layout in D.layouts_for(which):
                    with self.subTest(which=which, math=math, layout=layout):
                        runtime = runtime_from(inputs, math, layout)
                        results = D.compare_all(inputs, runtime, which, math_names=math_names())
                        planted = results[f"{math}|{layout}"]
                        self.assertTrue(planted["bit_identical"])
                        self.assertEqual(planted["differing_elements"], 0)
                        self.assertEqual(planted["max_ulp_diff"], 0)
                        self.assertTrue(results[D.closest(results)]["bit_identical"])

    def test_other_variants_are_not_identical(self):
        inputs = fake_inputs()
        runtime = runtime_from(inputs, "amax_cast_to_param_dtype_only", "concat_gate_up")
        results = D.compare_all(inputs, runtime, "w13", math_names=math_names())
        self.assertIn(D.closest(results), {k for k, r in results.items() if r["bit_identical"]})
        self.assertTrue(results["ours_current|concat_gate_up"]["bit_identical"])     # Step 15c-fix default decode
        current = results["ours_fp32_scales|concat_gate_up"]                       # the decode before Step 15c-fix
        self.assertFalse(current["bit_identical"])
        self.assertGreater(current["fraction_differing"], 0)
        self.assertGreater(current["max_ulp_diff"], 0)
        self.assertEqual(len(current["samples"]), D.SAMPLES)
        self.assertFalse(results["no_outer_scale|concat_gate_up"]["bit_identical"])
        self.assertFalse(results["amax_cast_to_param_dtype_only|interleaved_as_stored"]["bit_identical"])

    def test_transposed_w2_is_not_comparable(self):
        inputs = fake_inputs(4, 16, 32)
        runtime = runtime_from(inputs, "ours_current", "as_stored")
        results = D.compare_all(inputs, runtime, "w2", math_names=["ours_current"])
        self.assertFalse(results["ours_current|as_stored_transposed"]["comparable"])
        self.assertEqual(D.closest(results), "ours_current|as_stored")

    def test_failing_variant_is_recorded_not_raised(self):
        inputs = fake_inputs()
        runtime = D.apply_layout("concat_gate_up", D.decode_variant("ours_current", *inputs, torch.float32))  # op refuses fp32
        results = D.compare_all(inputs, runtime, "w13", math_names=["ours_current", "transformers_op_on_checkpoint"])
        self.assertIn("error", results["transformers_op_on_checkpoint|concat_gate_up"])
        self.assertTrue(results["ours_current|concat_gate_up"]["bit_identical"])

    def test_choose_global(self):
        per_tensor = {}
        for layer in (0, 1):
            for which, shape in (("w13", (4, 32, 32)), ("w2", (4, 16, 32))):
                inputs = fake_inputs(*shape, seed=layer)
                layout = "interleaved_as_stored" if which == "w13" else "as_stored"
                per_tensor[f"layer{layer:02d}.{which}"] = D.compare_all(inputs, runtime_from(inputs, "no_outer_scale", layout), which,
                                                                        math_names=math_names())
        math, layouts, table = D.choose_global(per_tensor, math_names())
        self.assertEqual(table[math]["tensors_bit_identical"], 4)
        self.assertEqual(table["no_outer_scale"]["tensors_bit_identical"], 4)
        self.assertEqual(math, "no_outer_scale")
        self.assertEqual(layouts, {"w13": "interleaved_as_stored", "w2": "as_stored"})
        self.assertLess(table["ours_current"]["tensors_bit_identical"], 4)

    def test_ulp_distance(self):
        one = torch.tensor([1.0], dtype=torch.bfloat16)
        nxt = torch.tensor([1.0078125], dtype=torch.bfloat16)          # 1 + 2^-7: next bf16 above 1
        self.assertEqual(int(D.ulp_distance(one, nxt)[0]), 1)
        self.assertEqual(int(D.ulp_distance(-one, -nxt)[0]), 1)
        zeros = (torch.tensor([0.0], dtype=torch.bfloat16), torch.tensor([-0.0], dtype=torch.bfloat16))
        self.assertEqual(int(D.ulp_distance(*zeros)[0]), 0)
        result = D.compare(*zeros)
        self.assertFalse(result["bit_identical"])           # -0 and +0 differ in bits, by 0 ULP
        self.assertEqual(result["differing_elements"], 1)
        self.assertEqual(result["max_ulp_diff"], 0)

    def test_layout_index_maps(self):
        decoded = torch.arange(2 * 8 * 8, dtype=torch.float32).reshape(2, 8, 8)
        for layout in D.LAYOUTS:
            candidate = D.apply_layout(layout, decoded)
            for flat in range(candidate.numel()):
                index = D.unravel(flat, tuple(candidate.shape))
                e, r, c = D.checkpoint_index(layout, index, tuple(decoded.shape))
                self.assertEqual(float(candidate[index]), float(decoded[e, r, c]), (layout, index))

    def test_samples_carry_provenance(self):
        inputs = fake_inputs()
        packed, scale, amax, denominator = inputs
        candidate = runtime_from(inputs, "ours_current", "concat_gate_up")
        runtime = candidate.clone()
        planted = [(0, 3, 5), (2, 31, 0), (3, 16, 17)]
        bits = runtime.view(torch.int16)
        for steps, index in zip((1, 2, 3), planted):
            bits[index] += steps                       # move by 1, 2, 3 ULPs
        result = D.compare(candidate, runtime)
        self.assertEqual(result["differing_elements"], 3)
        self.assertEqual(result["max_ulp_diff"], 3)
        samples = D.describe_samples(result["_sample_flat_indices"], "concat_gate_up", *inputs, candidate, runtime)
        self.assertEqual([tuple(s["runtime_index"]) for s in samples], [planted[2], planted[1], planted[0]])
        self.assertEqual([s["ulp_diff"] for s in samples], [3, 2, 1])
        for s in samples:
            e, r, c = s["checkpoint_index"]
            self.assertEqual(s["code"], int(nv.unpack(packed)[e, r, c]))
            self.assertEqual(s["block_scale"], float(scale[e, r, c // nv.BLOCK].float()))
            self.assertAlmostEqual(s["ours"], s["exact_value_float64"], delta=abs(s["exact_value_float64"]) * 2 ** -8 + 1e-12)
        clean = D.compare(candidate, candidate)
        self.assertTrue(clean["bit_identical"])
        self.assertEqual(len(clean["_sample_flat_indices"]), D.SAMPLES)


def write_tiny_nvfp4_checkpoint(directory, layers=range(6)):
    """A tiny Inkling2Loop checkpoint whose experts are NVFP4 (packed codes, fp8 block scales, amax, denominator)."""
    from safetensors.torch import load_file, save_file

    from fault_lora.memory import inkling2_faults as ik
    from fault_lora.models.inkling2_tiny import build_tiny_inkling2
    from test_inkling2_sst2_lora import tiny_code_source

    model = build_tiny_inkling2(seed=0)
    model.save_pretrained(directory)
    state = load_file(Path(directory) / "model.safetensors")
    source = tiny_code_source(model, layers)
    for layer in layers:
        for which in ik.TENSORS:
            key = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
            if key not in state:
                raise KeyError(f"{key} not in the saved tiny checkpoint")
            del state[key]
            for suffix in ("", "_scale", "_amax", "_outer_scale_denominator"):
                state[key + suffix] = source.get(ik.checkpoint_name(layer, which, suffix)).contiguous()
    save_file(state, Path(directory) / "model.safetensors", metadata={"format": "pt"})
    return source


@unittest.skipUnless(HAVE_TRANSFORMERS, "needs transformers >= 5.24 (.venv-inkling)")
class TinyCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.source = write_tiny_nvfp4_checkpoint(self.tmp / "snapshot")

    def load(self, capture_layers=(0, 5)):
        with D.LoaderTrace(capture_layers=capture_layers) as trace:
            model = Inkling2LoopForCausalLM.from_pretrained(self.tmp / "snapshot", dtype=torch.bfloat16)
        return model, trace

    def test_trace_records_the_real_loading_path(self):
        from transformers import core_model_loading as cml

        from fault_lora.memory import inkling2_faults as ik

        original = cml.Inkling2LoopDequantizeExperts.convert
        model, trace = self.load()
        self.assertIs(cml.Inkling2LoopDequantizeExperts.convert, original)      # wrappers removed on exit
        summary = trace.summary()
        self.assertEqual(summary["dequantize_calls"], 12)
        self.assertEqual(summary["interleave_calls"], 6)
        self.assertEqual(summary["dequantize_layers"], list(range(6)))
        self.assertEqual(summary["expert_checkpoint_keys_cast"], 6 * 2 * 4)
        self.assertEqual(summary["loading_report"]["missing_expert_keys"], [])
        self.assertEqual(set(trace.received), {(0, "w13"), (0, "w2"), (5, "w13"), (5, "w2")})
        calls = [c for c in trace.ops if "shadow_steps" in c]
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(c["shadow_first_chunk_bit_identical_to_op"] for c in calls))
        self.assertTrue(all(c["packed_values_exact_in_received_dtype"] for c in calls))
        for layer in (0, 5):
            params = ik.expert_parameters(model, layer)
            for which, param in params.items():
                target = next(s for s in trace.set_params if s["layer"] == layer and s["target_name"].endswith(
                    "gate_up_proj" if which == "w13" else "down_proj"))
                self.assertEqual(target["sha256"], D.tensor_sha256(param))
                received = trace.received[(layer, which)]
                decoded = D._transformers_op(*(received[k] for k in ("packed", "scale", "amax", "denominator")), torch.bfloat16)
                inputs = (self.source.packed(layer, which), *self.source.scales(layer, which))
                results = D.compare_all(inputs, param.detach(), which, extra={D.RECEIVED_VARIANT: (D.RECEIVED_DESCRIPTION, decoded)})
                layout = D.CURRENT_LAYOUT[which]
                self.assertTrue(results[f"{D.RECEIVED_VARIANT}|{layout}"]["bit_identical"])
                self.assertTrue(results[D.closest(results)]["bit_identical"])
        for loc in D.source_locations():
            self.assertTrue(loc["found"], loc)

    def test_diag_script_end_to_end(self):
        """scripts/diag_inkling2_decode.py on the tiny checkpoint with CPU in place of the GPU (loaders replaced)."""
        from fault_lora.evaluation import inkling2_hpc as H
        from fault_lora.memory import inkling2_faults as ik
        from test_inkling2_hpc_smoke import WordTokenizer, fake_sets

        snapshot = self.tmp / "snapshot"

        def load_model(path, device):
            model = Inkling2LoopForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
            model.eval()
            model.requires_grad_(False)
            return model, 0.0

        sets = fake_sets()
        patches = {"require_kernels": lambda: {}, "kernels_record": lambda stage: {"stage": stage},
                   "require_gpu": lambda *a, **k: torch.device("cpu"), "load_setup": lambda: {"snapshot": str(snapshot)},
                   "checkpoint_inputs": lambda setup, rehash=False: {"snapshot": setup["snapshot"]}, "load_model": load_model,
                   "load_tokenizer": lambda path: WordTokenizer(), "load_sets": lambda *a: sets,
                   "code_source": lambda path, stack: self.source}
        out = self.tmp / "diag.json"
        spec = importlib.util.spec_from_file_location("diag_inkling2_decode", ROOT / "scripts" / "diag_inkling2_decode.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        printed = io.StringIO()
        with ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(H, name, value))
            stack.enter_context(mock.patch.object(ik, "FAULT_LAYERS", tuple(range(6))))
            stack.enter_context(redirect_stdout(printed))
            script.main(["--layers", "0,1,5", "--out", str(out)])
        text = printed.getvalue()
        if os.environ.get("SHOW_DIAG_OUTPUT"):
            sys.__stdout__.write(text)
        self.assertTrue(text.rstrip().endswith("DIAG DONE"), text[-500:])
        report = json.loads(out.read_text())
        self.assertEqual(sorted(report["comparisons"]), [f"layer{lyr:02d}.{w}" for lyr in (0, 1, 5) for w in ("w13", "w2")])
        for key, rows in report["comparisons"].items():
            which = key.split(".")[1]
            self.assertIn(f"{D.RECEIVED_VARIANT}|{D.CURRENT_LAYOUT[which]}", report["bit_identical_per_tensor"][key])
            self.assertEqual(len(rows), len(D.layouts_for(which)) * (len(D.MATH_VARIANTS) + 1))
        for info in report["runtime_tensors"].values():
            params = [t for t in info.values() if t["kind"] == "parameter"]
            self.assertEqual(len(params), 2)
            self.assertTrue(all(t["state"] == "bf16" and t["unchanged_since_loader_set"] for t in params))
        g = report["closest_global"]
        self.assertEqual(g["table"][g["math"]]["tensors_bit_identical"], 6)
        closest_logits = report["logits"].get("closest", report["logits"]["current"])
        self.assertEqual(closest_logits["max_abs_diff"], 0.0)
        self.assertEqual(closest_logits["prompts"], 20)


if __name__ == "__main__":
    unittest.main()
