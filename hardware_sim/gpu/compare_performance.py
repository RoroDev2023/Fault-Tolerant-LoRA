import csv
import json
from pathlib import Path

root = Path("hardware_sim/experiments/resnet18_performance")

gpu = json.loads(
    (root / "gpu/a100/benchmark.json").read_text()
)

with (root / "scalesim/comparison.csv").open() as f:
    sim = {
        row["scenario"]: row
        for row in csv.DictReader(f)
    }

# Native SCALE-Sim sees identical dense GEMM geometry
# for original and reconstructed clustered weights.
sim["clustered"] = sim["original"].copy()

weight_sizes = {
    "original": 44688128,
    "clustered": 11173376,
    "clustered+lora": 11756496
}

rows = []

for name in ["original", "clustered", "clustered+lora"]:
    g = gpu["results"][name]
    s = sim[name]

    rows.append({
        "scenario": name,
        "scalesim_total_cycles":
            int(s["serial_sum_total_cycles"]),
        "scalesim_prefetch_inclusive_cycles":
            int(s["serial_sum_prefetch_inclusive_cycles"]),
        "scalesim_overhead_percent":
            float(s["overhead_percent_vs_original"]),
        "gpu_mean_latency_ms":
            g["mean_latency_ms"],
        "gpu_median_latency_ms":
            g["median_latency_ms"],
        "gpu_p95_latency_ms":
            g["p95_latency_ms"],
        "gpu_std_latency_ms":
            g["std_latency_ms"],
        "gpu_overhead_percent":
            g["overhead_percent"],
        "gpu_images_per_second":
            g["images_per_second"],
        "gpu_steady_allocated_MiB":
            g["steady_allocated_MiB"],
        "gpu_peak_allocated_MiB":
            g["peak_allocated_MiB"],
        "analytical_weight_storage_bytes":
            weight_sizes[name],
        "analytical_weight_storage_MiB":
            weight_sizes[name] / 1024**2,
        "scope":
            "SCALE-Sim dense-equivalent GEMMs; "
            "GPU synthetic dense-equivalent forward pass"
    })

out = root / "performance_comparison.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

print("GPU:", gpu["gpu"])

for row in rows:
    print(
        f"{row['scenario']:20s}"
        f" cycles={row['scalesim_total_cycles']:,}"
        f" GPU={row['gpu_mean_latency_ms']:.4f} ms"
        f" GPU overhead={row['gpu_overhead_percent']:+.2f}%"
    )

print("Saved:", out)
