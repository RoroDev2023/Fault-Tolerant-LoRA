"""Tiny Inkling2Loop model: SST-2 label scoring (shapes, padding invariance) and LoRA (options A and B).

Needs transformers >= 5.24 and peft (run with .venv-inkling); skipped in the main .venv.
"""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

try:
    from transformers import Inkling2LoopForCausalLM  # noqa: F401
    import peft  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

LABEL_IDS = [5, 7]
PAD = 0


def sequences(lengths, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(10, 250, (n,), generator=g).tolist() for n in lengths]


def tiny_code_source(model, layers, seed=0, outer_denominator=2688.0):
    """Synthetic checkpoint-format NVFP4 tensors shaped like the tiny model's experts.

    With the real outer denominator (2688) the decoded tiny expert weights are ~2e-5, too small to move a logit of the
    tiny model in float32; Step 15d tests that need faults to change the output pass outer_denominator=1.0 (~0.06).
    """
    from fault_lora.memory import inkling2_faults as ik

    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for layer in layers:
        params = ik.expert_parameters(model, layer)
        for which, param in params.items():
            e, rows, cols = param.shape
            tensors[ik.checkpoint_name(layer, which)] = torch.randint(0, 256, (e, rows, cols // 2), generator=g, dtype=torch.uint8)
            tensors[ik.checkpoint_name(layer, which, "_scale")] = (torch.rand(e, rows, cols // 16, generator=g) * 0.02 + 0.01).to(torch.float8_e4m3fn)
            tensors[ik.checkpoint_name(layer, which, "_amax")] = torch.rand(e, generator=g) + 1
            tensors[ik.checkpoint_name(layer, which, "_outer_scale_denominator")] = torch.tensor([float(outer_denominator)])
    return ik.CodeSource(tensors)


@unittest.skipUnless(HAVE, "needs transformers >= 5.24 and peft (.venv-inkling)")
class ScoringTests(unittest.TestCase):
    def setUp(self):
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        self.model = build_tiny_inkling2(seed=0)

    def test_shapes_and_accuracy_fields(self):
        from fault_lora.evaluation.inkling2_sst2 import label_logprobs, score

        seqs = sequences([5, 9, 12])
        lp = label_logprobs(self.model, seqs, LABEL_IDS, PAD)
        self.assertEqual(tuple(lp.shape), (3, 2))
        self.assertTrue(torch.all(lp <= 0))
        result = score(self.model, seqs, [0, 1, 1], LABEL_IDS, PAD, batch_size=2)
        self.assertEqual(result.num_examples, 3)
        self.assertEqual(len(result.margins), 3)
        self.assertTrue(0 <= result.accuracy <= 1)

    def test_padding_invariance(self):
        from fault_lora.evaluation.inkling2_sst2 import label_logprobs

        seqs = sequences([4, 11, 17, 6])
        with torch.no_grad():
            batch = label_logprobs(self.model, seqs, LABEL_IDS, PAD)
            for row, seq in enumerate(seqs):
                alone = label_logprobs(self.model, [seq], LABEL_IDS, PAD)
                torch.testing.assert_close(batch[row], alone[0], rtol=1e-5, atol=1e-5)

    def test_prompt_builders_end_with_the_answer_slot(self):
        from fault_lora.evaluation.inkling2_sst2 import ANSWER_PREFIX, CHAT_MODEL_TEXT, raw_prompt

        text = raw_prompt("a  fine film ", [("dull", 0), ("great", 1)])
        self.assertTrue(text.endswith("Review: a fine film\n" + ANSWER_PREFIX))
        self.assertIn("Sentiment: negative\n\n", text)
        self.assertEqual(CHAT_MODEL_TEXT, "<|message_model|><|content_text|>")


@unittest.skipUnless(HAVE, "needs transformers >= 5.24 and peft (.venv-inkling)")
class LoraTests(unittest.TestCase):
    def build(self, option, expert_layers=(0, 1, 2, 3)):
        from fault_lora.memory import inkling2_faults as ik
        from fault_lora.models import inkling2_lora as L
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2

        model = build_tiny_inkling2(seed=0)
        source = tiny_code_source(model, expert_layers)
        pattern = ik.generate_pattern(source, ik.fault_spec("adjacent", probability=0.05), seed=11, region="all",
                                      layers=expert_layers, num_experts=4)
        ik.write_expert_weights(model, source, expert_layers, pattern)
        return L.add_lora(model, option, expert_layers=expert_layers), source, pattern

    def test_parameter_counts_and_peft_expert_layout(self):
        from fault_lora.models import inkling2_lora as L

        a, _, _ = self.build("A")
        # q 64->64, k 64->32, v 64->32, o 64->64 (heads 4 x 16, kv 2 x 16), rank 4, six layers
        self.assertEqual(L.adapter_parameter_count(a), {"attention": 6 * 4 * (128 + 96 + 96 + 128), "experts": 0, "total": 10752})
        b, _, _ = self.build("B")
        counts = L.adapter_parameter_count(b)
        # per expert rank 4: gate_up 64 in / 64 out, down 32 in / 64 out; 4 experts; layers 0-3
        self.assertEqual(counts["experts"], 4 * 4 * 4 * ((64 + 64) + (32 + 64)))
        shapes = {n.split("experts.")[1]: tuple(p.shape) for n, p in b.named_parameters() if ".layers.0.mlp.experts" in n and "lora_" in n}
        self.assertIn((16, 64), shapes.values())          # lora_A: (rank * experts, in)
        self.assertFalse(any("layers.4.mlp.experts" in n and "lora_" in n for n, _ in b.named_parameters()))

    def test_one_step_changes_only_adapters(self):
        from fault_lora.models import inkling2_lora as L

        for option in ("A", "B"):
            model, source, _ = self.build(option)
            packed_before = {k: v.clone() for k, v in source.tensors.items()}
            base_before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" not in n}
            adapters_before = {n: p.detach().clone() for n, p in L.adapter_parameters(model).items()}
            seqs = sequences([6, 9, 7, 12, 5, 8])
            result = L.train_adapter(model, (seqs, [0, 1, 0, 1, 1, 0]), (seqs[:4], [0, 1, 0, 1]), LABEL_IDS, PAD,
                                     L.TrainConfig(batch_size=3, max_steps=1, evaluations_per_epoch=1))
            self.assertEqual(result["total_steps"], 1)
            for n, p in model.named_parameters():
                if "lora_" not in n:
                    self.assertTrue(torch.equal(p, base_before[n]), f"{option}: base parameter changed: {n}")
            changed = [n for n, p in L.adapter_parameters(model).items() if not torch.equal(p, adapters_before[n])]
            self.assertTrue(any("lora_B" in n for n in changed))
            for k, v in source.tensors.items():
                self.assertTrue(torch.equal(v, packed_before[k]), f"{option}: source codes changed: {k}")
            self.assertEqual(result["history"][0]["step"], 0)

    def test_looped_adapter_gradient_sums_three_visits(self):
        from fault_lora.evaluation.inkling2_sst2 import label_logits

        model, _, _ = self.build("A")
        layer = model.base_model.model.model.layers[2]          # looped (2..3) in the tiny model
        lora_b = layer.self_attn.q_proj.linear.lora_B["default"]
        visits = []

        def hook(module, inputs, output):
            entry = {"input": inputs[0].detach()}
            output.register_hook(lambda grad: entry.__setitem__("grad", grad.detach()))
            visits.append(entry)
        handle = lora_b.register_forward_hook(hook)
        model.train()
        logits, ids = label_logits(model, sequences([7, 9]), LABEL_IDS, PAD)
        torch.nn.functional.cross_entropy(logits[:, ids], torch.tensor([0, 1])).backward()
        handle.remove()
        self.assertEqual(len(visits), 3)
        parts = [torch.einsum("bso,bsr->or", v["grad"], v["input"]) for v in visits]
        self.assertTrue(all(float(p.abs().sum()) > 0 for p in parts))
        torch.testing.assert_close(lora_b.weight.grad, sum(parts), rtol=1e-5, atol=1e-7)

    def test_gradient_checkpointing_gives_the_same_gradients(self):
        from fault_lora.evaluation.inkling2_sst2 import label_logits
        from fault_lora.models import inkling2_lora as L

        grads = []
        for checkpointing in (False, True):
            model, _, _ = self.build("B")
            if checkpointing:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            logits, ids = label_logits(model, sequences([7, 9]), LABEL_IDS, PAD)
            torch.nn.functional.cross_entropy(logits[:, ids], torch.tensor([0, 1])).backward()
            grads.append({n: p.grad.clone() for n, p in L.adapter_parameters(model).items()})
        for name in grads[0]:
            torch.testing.assert_close(grads[1][name], grads[0][name], rtol=1e-4, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
