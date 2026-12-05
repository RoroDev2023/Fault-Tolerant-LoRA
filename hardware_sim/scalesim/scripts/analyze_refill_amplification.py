import math
import json
from collections import Counter
from pathlib import Path

import numpy as np


def analyze(k, n):
    array_rows = 64
    array_cols = 64
    total_capacity = 65536
    bandwidth = 160

    active_capacity = total_capacity // 2

    group_size = math.ceil(total_capacity / 100)
    active_groups = math.ceil(active_capacity / group_size)

    weights = k * n
    num_groups = weights // group_size + 1

    assert k % array_rows == 0
    assert n % array_cols == 0

    # Positions in the native prefetch stream.
    # Reverse rows within each WS demand fold.
    demand = (
        np.arange(weights, dtype=np.int64)
        .reshape(-1, array_rows, array_cols)
        [:, ::-1, :]
        .reshape(-1)
    )

    groups = demand // group_size

    # Consecutive requests in the same group do not
    # change the membership decision.
    transitions = np.r_[
        0,
        np.flatnonzero(groups[1:] != groups[:-1]) + 1
    ]

    start = 0
    histogram = Counter()
    examples = []

    for i in transitions:
        group = int(groups[i])
        old_start = start
        refills = 0

        while (group - start) % num_groups >= active_groups:
            start = (start + active_groups) % num_groups
            refills += 1

            if refills > num_groups:
                raise RuntimeError("Window traversal failed")

        if refills:
            histogram[refills] += 1

            if len(examples) < 10:
                examples.append({
                    "demand_position": int(demand[i]),
                    "demand_group": group,
                    "old_window_start": old_start,
                    "new_window_start": start,
                    "refills": refills
                })

    calls = 1 + sum(
        steps * events
        for steps, events in histogram.items()
    )

    slots_per_call = (
        math.ceil(active_capacity / bandwidth) * bandwidth
    )

    return {
        "weights": weights,
        "group_size": group_size,
        "active_groups": active_groups,
        "total_groups": num_groups,
        "predicted_prefetch_calls": calls,
        "predicted_request_slots": calls * slots_per_call,
        "refill_histogram": dict(histogram),
        "first_refill_events": examples
    }


layers = [
    ("layer3.0.conv1", 1152, 256, 3542400),
    ("layer3.0.conv2", 2304, 256, 15350400),
    ("layer4.0.conv1", 2304, 512, 49593600),
    ("layer4.0.conv2", 4608, 512, 276077600)
]

results = {}

for name, k, n, measured_slots in layers:
    report = analyze(k, n)

    report["measured_request_slots"] = measured_slots
    report["matches_measurement"] = (
        report["predicted_request_slots"] == measured_slots
    )

    results[name] = report

    print("\n", name)
    print(json.dumps(report, indent=2))

    assert report["matches_measurement"]

out = Path("results/source_investigation/refill_amplification.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2) + "\n")

print("\nAll predictions match native measurements.")
print("Saved:", out)
