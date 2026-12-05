import json
from bisect import bisect_right
from pathlib import Path
from collections import defaultdict
from statistics import mean

root = Path("results/forward_profile")
out = root / "offline_analysis"
out.mkdir(exist_ok=True)

CATEGORIES = [
    "conv_linear",
    "batch_norm",
    "activation",
    "pooling",
    "addition",
    "multiplication",
    "flatten",
    "other"
]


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


def external_id(event):
    return event.get("args", {}).get("External id")


def correlation(event):
    return event.get("args", {}).get("correlation")


def end_time(event):
    return event["ts"] + event["dur"]


def analyze(path):
    events = json.loads(path.read_text())["traceEvents"]

    # CPU annotations only, not GPU annotation duplicates.
    forwards = sorted(
        [
            e for e in events
            if e.get("cat") == "user_annotation"
            and e.get("name") == "resnet_forward"
            and e.get("ph") == "X"
        ],
        key=lambda e: e["ts"]
    )

    assert len(forwards) == 20, len(forwards)

    starts = [e["ts"] for e in forwards]

    cpu_ops = sorted(
        [
            e for e in events
            if e.get("cat") == "cpu_op"
            and e.get("ph") == "X"
        ],
        key=lambda e: (e["ts"], -e["dur"])
    )

    mapping = {}
    stacks = defaultdict(list)

    # Map each CPU operation to a forward pass
    # and its outermost recognized operator.
    for e in cpu_ops:
        i = bisect_right(starts, e["ts"]) - 1

        if i < 0:
            continue

        f = forwards[i]

        if e["pid"] != f["pid"] or e["tid"] != f["tid"]:
            continue

        if end_time(e) > end_time(f):
            continue

        stack = stacks[i]

        while stack and (
            e["ts"] >= end_time(stack[-1][0])
            or end_time(e) > end_time(stack[-1][0])
        ):
            stack.pop()

        kind = category(e["name"])

        inherited = next(
            (c for _, c in stack if c != "other"),
            None
        )

        kind = inherited or kind

        stack.append((e, kind))

        eid = external_id(e)

        if eid is not None:
            mapping[eid] = (i, kind)

    runtime_mapping = {}

    for e in events:
        if e.get("cat") == "cuda_runtime":
            corr = correlation(e)
            eid = external_id(e)

            if corr is not None and eid in mapping:
                runtime_mapping[corr] = mapping[eid]

    samples = [
        {
            "cuda_us": defaultdict(float),
            "kernels": defaultdict(int),
            "intervals": []
        }
        for _ in forwards
    ]

    unmatched = []

    kernels = [
        e for e in events
        if e.get("cat") == "kernel"
        and e.get("ph") == "X"
    ]

    for e in kernels:
        match = mapping.get(external_id(e))

        if match is None:
            match = runtime_mapping.get(correlation(e))

        if match is None:
            unmatched.append({
                "name": e["name"],
                "duration_us": e["dur"]
            })
            continue

        i, kind = match

        samples[i]["cuda_us"][kind] += e["dur"]
        samples[i]["kernels"][kind] += 1
        samples[i]["intervals"].append(
            (e["ts"], end_time(e))
        )

    # First profiled iteration excluded from steady-state
    # summary, but retained in the raw per-forward results.
    steady = samples[1:]

    timings = {
        c: mean(s["cuda_us"][c] for s in steady) / 1000
        for c in CATEGORIES
    }

    kernel_counts = {
        c: mean(s["kernels"][c] for s in steady)
        for c in CATEGORIES
    }

    spans = []
    busy_times = []

    for s in steady:
        intervals = sorted(s["intervals"])

        if not intervals:
            continue

        spans.append(
            max(b for a, b in intervals) - intervals[0][0]
        )

        # Union of kernel execution intervals.
        a, b = intervals[0]
        busy = 0

        for x, y in intervals[1:]:
            if x <= b:
                b = max(b, y)
            else:
                busy += b - a
                a, b = x, y

        busy_times.append(busy + b - a)

    assert spans, "No attributed kernel intervals"

    return {
        "source": str(path),
        "profiled_forwards": len(forwards),
        "steady_state_forwards": len(steady),
        "total_kernel_events": len(kernels),
        "unmatched_kernel_events": len(unmatched),
        "unmatched_kernel_duration_ms":
            sum(e["duration_us"] for e in unmatched) / 1000,
        "category_cuda_ms": timings,
        "category_kernels_per_forward": kernel_counts,
        "total_attributed_cuda_ms": sum(timings.values()),
        "kernel_span_ms": mean(spans) / 1000,
        "kernel_busy_ms": mean(busy_times) / 1000,
        "within_span_gap_ms":
            (mean(spans) - mean(busy_times)) / 1000,
        "per_forward": samples,
        "unmatched_kernels": unmatched
    }


results = {}

for name in ["original", "clustered", "clustered_lora"]:
    matches = list(root.glob(f"*/{name}_trace.json"))
    assert matches, f"Missing trace: {name}"

    path = max(matches, key=lambda p: p.stat().st_mtime)
    result = analyze(path)
    results[name] = result

    print(f"\n===== {name} =====")
    print("Source:", path)

    for c in CATEGORIES:
        ms = result["category_cuda_ms"][c]
        count = result["category_kernels_per_forward"][c]
        print(f"{c:20s} {ms:.6f} ms   kernels={count:.2f}")

    for key in [
        "total_kernel_events",
        "unmatched_kernel_events",
        "unmatched_kernel_duration_ms",
        "total_attributed_cuda_ms",
        "kernel_span_ms",
        "kernel_busy_ms",
        "within_span_gap_ms"
    ]:
        print(f"{key}: {result[key]}")

dest = out / "operator_breakdown.json"
dest.write_text(json.dumps(results, indent=2) + "\n")

print("\nSaved:", dest)
