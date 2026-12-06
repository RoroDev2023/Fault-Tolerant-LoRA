"""Tiny Inkling2Loop model: CPU forward pass and true weight sharing across loop visits.

Needs transformers >= 5.24 (run with .venv-inkling); skipped in the main .venv.
"""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
    from transformers import Inkling2LoopForCausalLM  # noqa: F401
    HAVE_INKLING = True
except ImportError:
    HAVE_INKLING = False


@unittest.skipUnless(HAVE_INKLING, "needs transformers >= 5.24 with Inkling2Loop (.venv-inkling)")
class TinyInkling2Tests(unittest.TestCase):
    def setUp(self):
        from fault_lora.models.inkling2_tiny import build_tiny_inkling2, looped_layer_indices, record_layer_visits

        self.model = build_tiny_inkling2(seed=0)
        self.config = self.model.config
        self.looped = looped_layer_indices(self.config)
        generator = torch.Generator().manual_seed(1)
        self.input_ids = torch.randint(2, self.config.unpadded_vocab_size, (2, 12), generator=generator)
        self.visits, self.output = record_layer_visits(self.model, self.input_ids)

    def test_forward_on_random_ids(self):
        logits = self.output.logits
        self.assertEqual(tuple(logits.shape), (2, 12, self.config.unpadded_vocab_size))
        self.assertTrue(torch.isfinite(logits).all())

    def test_visit_order_runs_the_loop_block_three_times(self):
        start, end, passes = self.config.loop_layer_index_start, self.config.loop_layer_index_end, self.config.loop_num_passes
        expected = list(range(start)) + list(range(start, end)) * passes + list(range(end, self.config.num_hidden_layers))
        self.assertEqual([index for index, _, _ in self.visits], expected)
        self.assertEqual(len(self.visits), self.config.total_num_hidden_layers)
        self.assertEqual(passes, 3)

    def test_looped_layers_share_the_same_parameter_objects_across_visits(self):
        layers = self.model.model.layers
        for index in self.looped:
            visits = [(module, params) for i, module, params in self.visits if i == index]
            self.assertEqual(len(visits), self.config.loop_num_passes)
            first_module, first = visits[0]
            self.assertIs(first_module, layers[index])
            for module, params in visits[1:]:
                self.assertIs(module, first_module)
                self.assertEqual(params.keys(), first.keys())
                for name, tensor in params.items():
                    self.assertIs(tensor, first[name], f"layer {index} {name} is a different object on a later pass")
                    self.assertEqual(tensor.data_ptr(), first[name].data_ptr())
        for index in set(range(self.config.num_hidden_layers)) - set(self.looped):
            self.assertEqual(sum(i == index for i, _, _ in self.visits), 1)

    def test_no_hidden_copies_of_loop_weights(self):
        # every parameter storage is distinct, so the loop does not duplicate weights anywhere in the model
        pointers = [p.data_ptr() for p in self.model.parameters()]
        self.assertEqual(len(pointers), len(set(pointers)))
        experts = self.model.model.layers[self.looped[0]].mlp.experts
        self.assertEqual(tuple(experts.gate_up_proj.shape), (4, 2 * 32, 64))
        self.assertEqual(tuple(experts.down_proj.shape), (4, 64, 32))


if __name__ == "__main__":
    unittest.main()
