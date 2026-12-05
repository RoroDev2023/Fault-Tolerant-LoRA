import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn

from fault_lora.models.resnet import build_resnet18
from fault_lora.models.lora import attach_lora, LoRALayer


WARMUP = 100
ITERATIONS = 1000
SEED = 42
K = 16

assert torch.cuda.is_available(), "CUDA unavailable"

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False

device = torch.device("cuda:0")

# Original model: synthetic dense weights.
original = build_resnet18(
    num_classes=10,
    pretrained=False
).eval()

# Clustered model: synthetic 16-value codebooks.
# Reconstruction happens BEFORE timed inference.
clustered = copy.deepcopy(original)

with torch.no_grad():
    for layer in clustered.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            w = layer.weight
            lo, hi = w.min(), w.max()

            if hi == lo:
                continue

            codebook = torch.linspace(
                lo.item(), hi.item(), K,
                dtype=w.dtype
            )

            indices = (
                (w - lo) / (hi - lo) * (K - 1)
            ).round().clamp(0, K - 1).long()

            w.copy_(codebook[indices])

# Clustered model with unmerged LoRA adapters.
clustered_lora = copy.deepcopy(clustered)

layout = attach_lora(
    clustered_lora,
    rank=4,
    alpha=4
)

assert len(layout) == 21

# Nonzero synthetic LoRA B weights.
with torch.no_grad():
    for layer in clustered_lora.modules():
        if isinstance(layer, LoRALayer):
            nn.init.normal_(layer.lora_B.weight, std=0.01)

models = {
    "original": original,
    "clustered": clustered,
    "clustered+lora": clustered_lora
}

x = torch.randn(1, 3, 96, 96).to(device)

out = Path("results/gpu_benchmark") / __import__(
    "datetime"
).datetime.now().strftime("%Y%m%d_%H%M%S")

out.mkdir(parents=True, exist_ok=False)

report = {
    "gpu": torch.cuda.get_device_name(0),
    "pytorch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.version.cuda,
    "git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "precision": "FP32",
    "tf32": False,
    "batch_size": 1,
    "input_shape": [1, 3, 96, 96],
    "warmup": WARMUP,
    "iterations": ITERATIONS,
    "seed": SEED,
    "clusters": K,
    "lora_rank": 4,
    "lora_alpha": 4,
    "scope": "synthetic dense-equivalent inference pilot",
    "results": {}
}


def save():
    (out / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


@torch.inference_mode()
def benchmark(name, model):
    print("\n===== " + name + " =====", flush=True)

    torch.cuda.empty_cache()

    model = model.to(device).eval()

    for _ in range(WARMUP):
        y = model(x)

    assert y.shape == (1, 10)
    assert torch.isfinite(y).all().item()

    del y
    torch.cuda.synchronize()

    steady_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    timings = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(ITERATIONS):
        start.record()
        y = model(x)
        end.record()

        end.synchronize()
        timings.append(start.elapsed_time(end))

        del y

    torch.cuda.synchronize()

    times = np.asarray(timings)

    result = {
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "mean_latency_ms": float(times.mean()),
        "median_latency_ms": float(np.median(times)),
        "p95_latency_ms": float(np.percentile(times, 95)),
        "std_latency_ms": float(times.std()),
        "min_latency_ms": float(times.min()),
        "max_latency_ms": float(times.max()),
        "images_per_second": float(1000 / times.mean()),
        "steady_allocated_MiB": steady_bytes / 1024**2,
        "peak_allocated_MiB":
            torch.cuda.max_memory_allocated() / 1024**2,
        "latency_samples_ms": timings
    }

    report["results"][name] = result
    save()

    print(json.dumps({
        k: v for k, v in result.items()
        if k != "latency_samples_ms"
    }, indent=2), flush=True)

    model.cpu()
    torch.cuda.empty_cache()


print("GPU:", report["gpu"], flush=True)
print("Saving results to:", out, flush=True)

save()

for name, model in models.items():
    benchmark(name, model)

baseline = report["results"]["original"]["mean_latency_ms"]

for result in report["results"].values():
    result["overhead_percent"] = (
        result["mean_latency_ms"] / baseline - 1
    ) * 100

save()

print("\n===== FINAL GPU COMPARISON =====")

for name, result in report["results"].items():
    print(
        f"{name:20s}"
        f" mean={result['mean_latency_ms']:.6f} ms"
        f" median={result['median_latency_ms']:.6f} ms"
        f" overhead={result['overhead_percent']:+.2f}%"
    )

print("\nSaved:", out / "benchmark.json")
