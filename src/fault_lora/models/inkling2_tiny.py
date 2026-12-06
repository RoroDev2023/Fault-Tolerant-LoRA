"""Tiny random-weight Inkling 2 Mini (Inkling2Loop) text model for CPU tests.

Same classes as thinkingmachines/Inkling-2-Mini (transformers Inkling2LoopTextConfig /
Inkling2LoopForCausalLM), with every dimension shrunk. The structure that matters for
fault experiments is kept: fused 3-D expert tensors with top-k routing, a block of
middle layers that runs several passes with shared weights, and both sliding and full
attention layer types inside and outside the loop.

Needs transformers >= 5.24 (the .venv-inkling environment). The import is deferred so
this module can be imported, but not used, from the main .venv.
"""

TINY_CONFIG = {
    "vocab_size": 256,
    "unpadded_vocab_size": 250,
    "hidden_size": 64,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 16,
    "sliding_window_size": 8,
    "d_rel": 4,
    "rel_extent": 16,
    "n_layers_per_attn_res_block": 2,
    "moe_intermediate_size": 32,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    # layers 2 and 3 are looped, as layers 6..17 are in the full model
    "loop_layer_index_start": 2,
    "loop_layer_index_end": 4,
    "loop_num_passes": 3,
    "loop_gate_rank": 8,
    "layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
    "max_position_embeddings": 128,
    "pad_token_id": 0,
    "eos_token_id": 1,
}


def tiny_inkling2_config(**overrides):
    from transformers import Inkling2LoopTextConfig

    return Inkling2LoopTextConfig(**{**TINY_CONFIG, **overrides})


def build_tiny_inkling2(seed=0, **overrides):
    """A randomly initialized tiny Inkling2LoopForCausalLM on CPU, in eval mode."""
    import torch
    from transformers import Inkling2LoopForCausalLM

    torch.manual_seed(seed)
    return Inkling2LoopForCausalLM(tiny_inkling2_config(**overrides)).eval()


def looped_layer_indices(config):
    return list(range(config.loop_layer_index_start, config.loop_layer_index_end))


def record_layer_visits(model, input_ids):
    """Run one forward pass; return, in call order, (layer index, module, {name: parameter}) per decoder-layer call."""
    import torch

    visits, handles = [], []
    for index, layer in enumerate(model.model.layers):
        def hook(module, args, index=index):
            visits.append((index, module, dict(module.named_parameters())))
        handles.append(layer.register_forward_pre_hook(hook))
    try:
        with torch.no_grad():
            output = model(input_ids=input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return visits, output
