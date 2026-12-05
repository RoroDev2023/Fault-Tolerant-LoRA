"""Reproduce native read-buffer residency overestimation.

No simulator source modifications or full-model execution.
"""

import inspect
import json
import numpy as np

from scalesim.memory.read_buffer import read_buffer


class RecordingPort:
    def __init__(self):
        self.requests = []

    def get_latency(self):
        return 1

    def service_reads(
        self,
        incoming_cycles_arr,
        incoming_requests_arr_np
    ):
        self.requests.append(
            incoming_requests_arr_np.copy()
        )
        return incoming_cycles_arr + 1


port = RecordingPort()
buf = read_buffer()

buf.set_params(
    backing_buf_obj=port,
    total_size_bytes=65536,
    word_size=1,
    active_buf_frac=0.5,
    hit_latency=1,
    backing_buf_bw=160,
    num_bank=1,
    enable_layout_evaluation=False,
    use_ramulator_trace=False
)

buf.fetch_matrix = np.arange(
    64000, dtype=np.int64
).reshape(-1, 160)

buf.prepare_hashed_buffer()
buf.prefetch_active_buffer(start_cycle=0)

fetched = set(
    port.requests[0][port.requests[0] >= 0].tolist()
)

logical = {
    addr for addr in range(64000)
    if buf.active_buffer_hit(addr)
}

report = {
    "source": inspect.getfile(read_buffer),
    "active_capacity": buf.active_buf_size,
    "actually_fetched": len(fetched),
    "logical_resident_addresses": len(logical),
    "false_hits": len(logical - fetched),
    "false_misses": len(fetched - logical),
    "false_hit_addresses": sorted(logical - fetched)
}

print(json.dumps(report, indent=2))

assert len(fetched) == 32768
assert len(logical) == 32800
assert sorted(logical - fetched) == list(range(32768, 32800))
