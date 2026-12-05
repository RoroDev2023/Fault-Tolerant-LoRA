import copy
import json
import subprocess
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity, record_function

from fault_lora.models.resnet import build_resnet18
from fault_lora.models.lora import attach_lora, LoRALayer

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

WARMUP = 100
ITERATIONS = 20

original = build_resnet18(
    num_classes=10, pretrained=False
).eval()

clustered = copy.deepcopy(original)

with torch.no_grad():
    for layer in clustered.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            w = layer.weight
            lo, hi = w.min(), w.max()

            if hi == lo:
                continue

            codebook = torch.linspace(
                lo.item(), hi.item(), 16, dtype=w.dtype
            )

            indices = (
                (w - lo) / (hi - lo) * 15
            ).round().clamp(0, 15).long()

            w.copy_(codebook[indices])

lora = copy.deepcopy(clustered)
assert len(attach_lora(lora, rank=4, alpha=4)) == 21

with torch.no_grad():
    for layer in lora.modules():
        if isinstance(layer, LoRALayer):
            nn.init.normal_(layer.lora_B.weight, std=0.01)

models = {
    "original": original,
    "clustered": clustered,
    "clustered_lora": lora
}

x = torch.randn(1, 3, 96, 96).cuda()

out = Path("results/forward_profile") / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)
out.mkdir(parents=True, exist_ok=False)

def category(name):
    if name in ("aten::conv2d", "aten::linear"):
        return "conv_linear"
    if "batch_norm" in name:
        return "batch_norm"
    if "relu" in name:
        return "activation"
    if "pool" in name:
        return "pooling"
    if name in ("aten::add", "aten::add_"):
        return "addition"
    if name in ("aten::mul", "aten::mul_"):
        return "multiplication"
    if name == "aten::flatten":
        return "flatten"
    return "other"

report = {
    "gpu": torch.cuda.get_device_name(0),
    "pytorch": torch.__version__,
    "cuda": torch.version.cuda,
    "git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "iterations": ITERATIONS,
    "warmup": WARMUP,
    "precision": "FP32",
    "tf32": False,
    "input_shape": list(x.shape),
    "scope": "Synthetic eager forward-pass operator profiling",
    "results": {}
}

for name, model in models.items():
    if name == "original":
        continue


    print("\n=====", name, "=====", flush=True)

    model.cuda().eval()

    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)

        torch.cuda.synchronize()

        with profile(
            activities=[
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ],
            record_shapes=True
        ) as prof:

            for _ in range(ITERATIONS):
                with record_function("resnet_forward"):
                    y = model(x)

                torch.cuda.synchronize()

    prof.export_chrome_trace(
        str(out / f"{name}_trace.json")
    )


    print("Raw trace saved:", name, flush=True)

    model.cpu()
    del prof, y
    torch.cuda.empty_cache()

print("\nSaved:", out)
