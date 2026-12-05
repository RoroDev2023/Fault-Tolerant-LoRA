import csv
import json
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime

import numpy as np

from scalesim.scale_sim import scalesim
from scalesim.memory.double_buffered_scratchpad_mem import (
    double_buffered_scratchpad
)

layer = sys.argv[1] if len(sys.argv) > 1 else "layer3.0.conv2"

root = Path("hardware_sim/scalesim")
config = root / "experiments/upstream_reference/configs/ws_64k_bw160.cfg"
workload = root / "workloads/original_gemm.csv"

import scalesim.scale_sim as sim_module
upstream = Path(sim_module.__file__).resolve().parents[1]
assert upstream.name == "scale-sim-upstream-numpy-compat", upstream

layout = upstream / "layouts/conv_nets/test.csv"

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out = Path("results/upstream_stall_analysis") / f"{layer}_{stamp}"
out.mkdir(parents=True)

with workload.open() as f:
    rows = list(csv.reader(f))

selected = [r for r in rows[1:] if r and r[0].strip() == layer]
assert len(selected) == 1, selected

topology = out / "layer.csv"
with topology.open("w") as f:
    csv.writer(f).writerows([rows[0], selected[0]])

raw = Counter()
critical = Counter()
traffic = Counter()
seen_weights = set()
cursor_positions = Counter()
prefetch_samples = []
native_driver = double_buffered_scratchpad.service_memory_requests

def scalar(x):
    return float(np.asarray(x).flat[0])

def instrumented(self, *args, **kwargs):
    pending = {}

    def wrap_read(original, buffer, name):
        def wrapped(incoming_requests_arr_np, incoming_cycles_arr):
            result = original(
                incoming_requests_arr_np=incoming_requests_arr_np,
                incoming_cycles_arr=incoming_cycles_arr
            )
            pending[name] = (
                scalar(result) - scalar(incoming_cycles_arr)
                - buffer.get_hit_latency()
            )
            return result
        return wrapped

    old_i = self.ifmap_buf.service_reads
    old_f = self.filter_buf.service_reads
    old_o = self.ofmap_buf.service_writes

    port = self.filter_buf.backing_buffer
    old_port = port.service_reads

    def backing_reads(incoming_cycles_arr, incoming_requests_arr_np):
        a = np.asarray(incoming_requests_arr_np)
        traffic["request_slots"] += a.size
        traffic["valid_requests"] += int(np.count_nonzero(a >= 0))
        traffic["prefetch_calls"] += 1

        valid = a[a >= 0].astype(np.int64)
        seen_weights.update(np.unique(valid).tolist())

        cursor = int(self.filter_buf.next_line_prefetch_idx)
        cursor_positions[cursor] += 1

        if len(prefetch_samples) < 10:
            prefetch_samples.append({
                "call": traffic["prefetch_calls"],
                "cursor": cursor,
                "first_address": int(valid[0]) if valid.size else None,
                "last_address": int(valid[-1]) if valid.size else None
            })

        return old_port(
            incoming_cycles_arr=incoming_cycles_arr,
            incoming_requests_arr_np=incoming_requests_arr_np
        )

    def output_writes(incoming_requests_arr_np, incoming_cycles_arr_np):
        result = old_o(
            incoming_requests_arr_np=incoming_requests_arr_np,
            incoming_cycles_arr_np=incoming_cycles_arr_np
        )

        pending["OFMAP"] = (
            scalar(result) - scalar(incoming_cycles_arr_np)
        )

        maximum = max(pending.values())

        for name, delay in pending.items():
            raw[name] += int(max(0, delay))

        if maximum > 0:
            winners = sorted(
                name for name, delay in pending.items()
                if delay == maximum
            )
            critical["+".join(winners)] += int(maximum)

        pending.clear()
        return result

    self.ifmap_buf.service_reads = wrap_read(
        old_i, self.ifmap_buf, "IFMAP"
    )
    self.filter_buf.service_reads = wrap_read(
        old_f, self.filter_buf, "FILTER"
    )
    self.ofmap_buf.service_writes = output_writes
    port.service_reads = backing_reads

    try:
        result = native_driver(self, *args, **kwargs)

        assert sum(critical.values()) == self.stall_cycles, (
            critical, self.stall_cycles
        )
        return result
    finally:
        self.ifmap_buf.service_reads = old_i
        self.filter_buf.service_reads = old_f
        self.ofmap_buf.service_writes = old_o
        port.service_reads = old_port

double_buffered_scratchpad.service_memory_requests = instrumented

try:
    sim = scalesim(
        save_disk_space=True,
        verbose=False,
        config=str(config),
        topology=str(topology),
        layout=str(layout),
        input_type_gemm=True
    )
    sim.run_scale(top_path=str(out))
finally:
    double_buffered_scratchpad.service_memory_requests = native_driver

report = {
    "layer": layer,
    "raw_operand_stalls_may_overlap": dict(raw),
    "critical_stall_attribution": dict(critical),
    "total_attributed_stalls": sum(critical.values()),
    "unique_filter_addresses_fetched": len(seen_weights),
    "expected_weight_positions": int(selected[0][2]) * int(selected[0][3]),
    "most_common_cursor_positions": cursor_positions.most_common(10),
    "first_ten_prefetches": prefetch_samples,
    "filter_backing_traffic": dict(traffic)
}

print(json.dumps(report, indent=2))

(out / "stall_attribution.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n===== NATIVE COMPUTE REPORT =====")
print(next(out.rglob("COMPUTE_REPORT.csv")).read_text())
print("Saved:", out)
