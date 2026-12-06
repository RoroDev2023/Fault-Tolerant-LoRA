"""Step 15b, Step 6: arithmetic GPU-memory estimate for Inkling 2 Mini on one 80 GB GPU (nothing is run on a GPU).

Inputs are the recorded inventory (results/inkling2/architecture.json), the config, and the adapter
counts measured on the meta-device model. Everything else is stated as an assumption in the output.
Writes results/inkling2/gpu_memory_estimate.json.

Where the codes live: the packed NVFP4 codes + scales (layers 0-19) stay on CPU (inkling2_faults.CodeSource).
A faulty base is built once per pattern: per layer and fused tensor, the pattern is regenerated from
(seed, record name) and checked against its checksum, applied to a copy of the packed codes, decoded in
8-expert chunks to bf16 exactly as transformers does, and copied into the GPU parameter
(inkling2_faults.write_expert_weights). Only bf16 decoded weights are on the GPU.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GB = 1e9
ADAPTERS = {"A": 1_671_168, "B": 84_246_528, "B_experts": 82_575_360}   # measured, meta-device Inkling2LoopForCausalLM


def main():
    arch = json.loads((ROOT / "results/inkling2/architecture.json").read_text())
    cfg = json.loads((ROOT / "results/inkling2/hf_files/config.json").read_text())["text_config"]
    hidden, vocab, experts, top_k, inter = cfg["hidden_size"], cfg["vocab_size"], 128, 8, 1152
    text_params = arch["hf_model"]["text_path_params"]
    loop = cfg["loop_config"]
    visits = cfg["num_hidden_layers"] + (loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"])
    nvfp4_visits = sum(loop["num_passes"] if loop["core_start"] <= l < loop["core_end"] else 1 for l in range(20))
    weights = text_params * 2 / GB
    gate_up, down = experts * 2 * inter * hidden * 2 / GB, experts * hidden * inter * 2 / GB

    def activations(batch, seq):
        tokens = batch * seq
        hidden_state = tokens * hidden * 2 / GB
        moe = tokens * top_k * (2 * inter + inter + hidden) * 2 / GB         # gate_up out, act, down out per routed copy
        logits = batch * vocab * 4 / GB                                        # logits_to_keep=1, float32
        return {"hidden_state_gb": hidden_state, "moe_transient_gb": moe, "last_logits_gb": logits}

    out = {"assumptions": [
        "bf16 decoded weights for the whole text path (all experts decoded, incl. MXFP8 layers 20-23); vision tower not loaded",
        "use_cache=False, logits_to_keep=1, SDPA attention (no S x S score tensor kept)",
        "adapters float32 (measured: peft upcasts them); AdamW state = 2 x params; grads = params",
        "peft ParamWrapper casts the factors to the parameter dtype, so W' = W + s*B_e A_e is bf16 (peft 0.22.0 source)",
        "CUDA context / allocator fragmentation not included; budget ~2-4 GB for it",
        "not measured on a GPU: these are lower-bound arithmetic estimates"],
        "inputs": {"text_path_params": text_params, "hidden": hidden, "vocab": vocab, "layer_visits": visits,
                   "nvfp4_expert_layer_visits": nvfp4_visits, "adapter_params": ADAPTERS},
        "weights_bf16_gb": weights,
        "expert_tensor_bf16_gb": {"gate_up_proj": gate_up, "down_proj": down}}

    out["a_evaluation"] = {f"batch{b}_seq{s}": dict(activations(b, s), total_gb=weights + sum(activations(b, s).values()))
                           for b, s in ((16, 96), (16, 180), (32, 180))}
    adam_a = ADAPTERS["A"] * 4 * 4 / GB
    adam_b = ADAPTERS["B"] * 4 * 4 / GB
    train = {}
    for b, s in ((8, 96), (8, 180)):
        act = activations(b, s)
        saved = visits * act["hidden_state_gb"]                                  # checkpointed layer inputs
        layer = 12 * act["hidden_state_gb"] + 2 * act["moe_transient_gb"]        # one recomputed layer + its backward (rough)
        train[f"batch{b}_seq{s}"] = {"checkpoint_inputs_gb": saved, "one_layer_recompute_gb": layer,
                                     "total_gb": weights + adam_a + saved + layer + act["last_logits_gb"]}
    out["b_option_A_training"] = {"adapter_param_grad_adam_gb": adam_a, **train}
    wprime = gate_up + down
    b8 = train["batch8_seq96"]
    out["c_option_B_training"] = {
        "adapter_param_grad_adam_gb": adam_b,
        "with_checkpointing": {"live_W_prime_and_its_grad_one_layer_gb": 2 * wprime,
                               "total_batch8_seq96_gb": b8["total_gb"] - adam_a + adam_b + 2 * wprime},
        "without_checkpointing": {"retained_W_prime_gb": nvfp4_visits * wprime,
                                  "note": f"{nvfp4_visits} NVFP4-layer visits x {wprime:.2f} GB kept for backward: does not fit"}}
    path = ROOT / "results/inkling2/gpu_memory_estimate.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
