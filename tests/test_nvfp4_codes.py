"""NVFP4 codec: pack/unpack round trip, the 16-value grid, the D3 level map, and transformers equivalence."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fault_lora.memory import nvfp4_codes as nv

try:
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
    HAVE_HF_OP = True
except ImportError:
    HAVE_HF_OP = False


def random_expert_tensors(experts=3, rows=8, columns=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (experts, rows, columns // 2), generator=g, dtype=torch.uint8)
    scale = (torch.rand(experts, rows, columns // 16, generator=g) * 3 + 0.01).to(torch.float8_e4m3fn)
    amax = torch.rand(experts, generator=g) * 5 + 0.1
    denominator = torch.tensor([2688.0])
    return packed, scale, amax, denominator


class CodecTests(unittest.TestCase):
    def test_pack_unpack_round_trip(self):
        packed = torch.arange(256, dtype=torch.uint8).reshape(4, 64)
        codes = nv.unpack(packed)
        self.assertEqual(tuple(codes.shape), (4, 128))
        self.assertTrue(torch.equal(nv.pack(codes), packed))
        self.assertEqual(codes[0, :4].tolist(), [0, 0, 1, 0])     # byte 0 -> (0, 0); byte 1 -> low 1, high 0
        self.assertEqual(nv.unpack(torch.tensor([[0xA3]], dtype=torch.uint8)).tolist(), [[0x3, 0xA]])
        g = torch.Generator().manual_seed(1)
        codes = torch.randint(0, 16, (5, 6, 32), generator=g, dtype=torch.uint8)
        self.assertTrue(torch.equal(nv.unpack(nv.pack(codes)), codes))

    def test_every_code_decodes_to_its_grid_value(self):
        codes = torch.arange(16, dtype=torch.uint8).reshape(1, 1, 16)
        scale = torch.ones(1, 1, 1).to(torch.float8_e4m3fn)
        out = nv.decode_codes(codes, scale, torch.ones(1), torch.ones(1), dtype=torch.float32)
        self.assertEqual(out.reshape(-1).tolist(), list(nv.E2M1_VALUES))
        self.assertTrue(torch.signbit(out.reshape(-1)[8]))       # code 8 is -0
        self.assertFalse(torch.signbit(out.reshape(-1)[0]))

    def test_level_map_is_d3_and_monotone(self):
        self.assertEqual(nv.LEVEL_VALUES, (-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
        self.assertTrue(all(b >= a for a, b in zip(nv.LEVEL_VALUES, nv.LEVEL_VALUES[1:])))
        self.assertEqual((nv.NEG_ZERO_LEVEL, nv.POS_ZERO_LEVEL), (7, 8))
        self.assertTrue(str(nv.LEVEL_VALUES[7]) == "-0.0" and str(nv.LEVEL_VALUES[8]) == "0.0")
        codes = torch.arange(16, dtype=torch.uint8)
        self.assertTrue(torch.equal(nv.levels_to_codes(nv.codes_to_levels(codes)), codes))
        self.assertEqual(sorted(nv.CODE_TO_LEVEL), list(range(16)))

    def test_interleave_round_trip(self):
        t = torch.arange(2 * 6 * 3).reshape(2, 6, 3)
        d = nv.deinterleave_gate_up(t)
        self.assertTrue(torch.equal(d[:, :3], t[:, 0::2]) and torch.equal(d[:, 3:], t[:, 1::2]))
        self.assertTrue(torch.equal(nv.interleave_gate_up(d), t))

    @unittest.skipUnless(HAVE_HF_OP, "needs transformers 5.26 (.venv-inkling)")
    def test_matches_transformers_dequantization_bitwise(self):
        packed, scale, amax, denominator = random_expert_tensors(experts=10)   # > one 8-expert chunk
        # without a model the op falls back to bfloat16, the dtype it loads the experts in
        op = lambda *t: Inkling2LoopDequantizeExperts().convert(dict(zip("wsad", t)), list("wsad"), ["out"])["out"]
        # the op called on the stored tensors (Part 2's comparison) = the old fp32-scale decode
        ref = op(packed, scale, amax, denominator)
        old = nv.decode_packed(packed, scale, amax, denominator, torch.bfloat16, decode=nv.DECODE_FP32_SCALES)
        self.assertEqual(ref.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(old.view(torch.int16), ref.view(torch.int16)))
        # from_pretrained's loader casts every source to bf16 before the op = the default decode (Step 15c-fix)
        loaded = op(*(t.to(torch.bfloat16) for t in (packed, scale, amax, denominator)))
        ours = nv.decode_packed(packed, scale, amax, denominator, torch.bfloat16)
        self.assertTrue(torch.equal(ours.view(torch.int16), loaded.view(torch.int16)))
        self.assertFalse(torch.equal(ours.view(torch.int16), old.view(torch.int16)))     # amax here is not bf16-exact
        hf_gate_up = Interleave(dim=1).convert({"x": nv.decode_packed(packed, scale, amax, denominator)}, ["x"], ["y"])["y"]
        self.assertTrue(torch.equal(nv.deinterleave_gate_up(nv.decode_packed(packed, scale, amax, denominator)), hf_gate_up))


if __name__ == "__main__":
    unittest.main()
