"""LoRA for Inkling 2 Mini (Step 15b), through peft 0.22.0.

Option A (default): rank 4, alpha 4, B = 0, on the attention q, k, v, o projections
(``self_attn.{q,k,v,o}_proj.linear``) of all 24 physical layers. A looped layer is one module
visited three times, so it has one adapter, and its gradient sums the three visits.

Option B: Option A plus LoRA on the fused expert tensors (``mlp.experts.gate_up_proj`` /
``down_proj``) of layers 0-19, via peft ``target_parameters``. peft's ``ParamWrapper`` gives
every expert its own rank-r pair: ``lora_A`` is Linear(in, r * num_experts) and ``lora_B`` is
Linear(r * num_experts, out), reshaped per expert; a 3-D parameter is read as
(experts, out, in), which is transformers' layout. During the experts' forward the tensor is
reparametrized as W + (alpha / r) * B_e A_e with one ``baddbmm``, which materializes a new
full-size expert tensor for that layer.

Training (``train_adapter``): cross-entropy over the two label-token logits of
``inkling2_sst2.label_logits``; base frozen; AdamW; cosine schedule per step; gradient
clipping 1.0; gradient checkpointing. The checkpoint is chosen on the selection split by
(accuracy, -cross-entropy), strict improvement only, with the untrained adapter (B = 0) as
evaluation point 0, as in the TinyBERT recipe.
"""

from dataclasses import asdict, dataclass
import math
import re

import torch
import torch.nn.functional as F

ATTENTION_PATTERN = r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear$"
EXPERT_LAYERS = tuple(range(20))     # NVFP4 layers (D1); layers 20-23 are MXFP8 and reliable


def expert_parameter_names(model, layers=EXPERT_LAYERS):
    names = []
    for name, _ in model.named_parameters():
        match = re.search(r"\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", name)
        if match and int(match.group(1)) in layers:
            names.append(name)
    return names


def lora_config(model, option="A", *, rank=4, alpha=4.0, expert_layers=EXPERT_LAYERS):
    from peft import LoraConfig

    if option not in ("A", "B"):
        raise ValueError("option must be 'A' or 'B'")
    kwargs = {"r": rank, "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none", "init_lora_weights": True,
              "target_modules": ATTENTION_PATTERN}
    if option == "B":
        kwargs["target_parameters"] = expert_parameter_names(model, expert_layers)
    return LoraConfig(**kwargs)


def add_lora(model, option="A", **kwargs):
    """Freeze the base, attach the adapters, return the peft model."""
    from peft import get_peft_model

    model.requires_grad_(False)
    return get_peft_model(model, lora_config(model, option, **kwargs))


def adapter_parameters(model):
    return {name: p for name, p in model.named_parameters() if "lora_" in name}


def adapter_parameter_count(model):
    counts = {"attention": 0, "experts": 0}
    for name, p in adapter_parameters(model).items():
        counts["experts" if ".mlp.experts" in name else "attention"] += p.numel()
    counts["total"] = counts["attention"] + counts["experts"]
    return counts


@dataclass
class TrainConfig:
    epochs: int = 1
    evaluations_per_epoch: int = 2
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    seed: int = 42
    gradient_checkpointing: bool = True
    selection_batch_size: int = 16
    max_steps: int | None = None       # for tests and pilots


def selection_metrics(model, sequences, labels, label_ids, pad_id, batch_size, device=None):
    from fault_lora.evaluation.inkling2_sst2 import label_logits

    was_training = model.training
    model.eval()
    correct, loss_sum = 0, 0.0
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            logits, ids = label_logits(model, sequences[start:start + batch_size], label_ids, pad_id, device)
            pair = logits[:, ids]
            target = torch.tensor(labels[start:start + batch_size], device=pair.device)
            loss_sum += float(F.cross_entropy(pair, target, reduction="sum"))
            correct += int((pair.argmax(-1) == target).sum())
    model.train(was_training)
    return {"accuracy": correct / len(labels), "cross_entropy_loss": loss_sum / len(labels), "num_correct": correct, "num_examples": len(labels)}


def selection_key(metrics):
    return (metrics["accuracy"], -metrics["cross_entropy_loss"])


def check_no_dropout(model):
    active = [name for name, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    if active:
        raise ValueError(f"Dropout would make train mode differ from eval mode: {active[:3]}")


def train_adapter(model, train, selection, label_ids, pad_id, config=TrainConfig(), device=None, on_step=None):
    """Train the adapters of a peft model. ``train``/``selection`` are (token-id sequences, labels).

    Train mode only switches on gradient checkpointing (the model has no dropout; checked).
    Returns the history and the selected adapter state (CPU copies).
    """
    from fault_lora.evaluation.inkling2_sst2 import label_logits

    check_no_dropout(model)
    params = adapter_parameters(model)
    if not params or any(not p.requires_grad for p in params.values()):
        raise ValueError("No trainable adapter parameters")
    frozen = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    if frozen:
        raise ValueError(f"Base parameters are trainable: {frozen[:3]}")
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    sequences, labels = train
    steps_per_epoch = math.ceil(len(labels) / config.batch_size)
    total = config.epochs * steps_per_epoch if config.max_steps is None else min(config.max_steps, config.epochs * steps_per_epoch)
    optimizer = torch.optim.AdamW(list(params.values()), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total) / total)))
    eval_steps = sorted({min(total, round(steps_per_epoch * (e + f / config.evaluations_per_epoch)))
                         for e in range(config.epochs) for f in range(1, config.evaluations_per_epoch + 1)} | {total})
    snapshot = lambda: {n: p.detach().to("cpu", copy=True) for n, p in params.items()}
    first = selection_metrics(model, *selection, label_ids, pad_id, config.selection_batch_size, device)
    history = [{"step": 0, "epoch": 0.0, "selection": first}]
    best_key, best_state, best_step = selection_key(first), snapshot(), 0
    generator = torch.Generator().manual_seed(config.seed)
    step = 0
    model.train()
    for epoch in range(config.epochs):
        order = torch.randperm(len(labels), generator=generator).tolist()
        for start in range(0, len(order), config.batch_size):
            if step >= total:
                break
            batch = order[start:start + config.batch_size]
            logits, ids = label_logits(model, [sequences[i] for i in batch], label_ids, pad_id, device)
            loss = F.cross_entropy(logits[:, ids], torch.tensor([labels[i] for i in batch], device=logits.device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            loss = loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), config.max_grad_norm)
            optimizer.step()
            schedule.step()
            step += 1
            if on_step is not None:
                on_step(step, float(loss), float(norm))
            if step in eval_steps:
                metrics = selection_metrics(model, *selection, label_ids, pad_id, config.selection_batch_size, device)
                history.append({"step": step, "epoch": step / steps_per_epoch, "selection": metrics, "train_loss_last": float(loss)})
                if selection_key(metrics) > best_key:
                    best_key, best_state, best_step = selection_key(metrics), snapshot(), step
    model.eval()
    return {"history": history, "selected_step": best_step, "selected_state": best_state, "config": asdict(config), "total_steps": total}
