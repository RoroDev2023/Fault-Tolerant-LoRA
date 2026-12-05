import copy
import json
from collections import Counter
from pathlib import Path

import torch
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

from fault_lora.models.resnet import build_resnet18
from fault_lora.models.lora import attach_lora

torch.manual_seed(42)

original = build_resnet18(
    num_classes=10,
    pretrained=False
).eval()

lora = copy.deepcopy(original)
attach_lora(lora, rank=4, alpha=4)

x = torch.randn(1, 3, 96, 96)

out = Path("results/forward_graph")
out.mkdir(parents=True, exist_ok=True)

for name, model in [
    ("original", original),
    ("clustered_lora", lora)
]:
    graph = symbolic_trace(model)

    with torch.no_grad():
        ShapeProp(graph).propagate(x)

    modules = dict(graph.named_modules())

    rows = []
    counts = Counter()

    for node in graph.graph.nodes:

        if node.op == "call_module":
            kind = type(modules[node.target]).__name__
        elif node.op == "call_function":
            kind = getattr(
                node.target, "__name__", str(node.target)
            )
        else:
            kind = str(node.target)

        meta = node.meta.get("tensor_meta")

        shape = (
            list(meta.shape)
            if hasattr(meta, "shape")
            else None
        )

        row = {
            "node": node.name,
            "operation": node.op,
            "operator_type": kind,
            "target": str(node.target),
            "dependencies": [
                n.name for n in node.all_input_nodes
            ],
            "output_shape": shape
        }

        rows.append(row)

        if node.op in (
            "call_module",
            "call_function",
            "call_method"
        ):
            counts[kind] += 1

    report = {
        "model": name,
        "input_shape": list(x.shape),
        "operator_counts": dict(counts),
        "total_operator_nodes": sum(counts.values()),
        "graph": rows
    }

    (out / f"{name}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    (out / f"{name}_graph.txt").write_text(
        str(graph.graph)
    )

    print(f"\n===== {name} =====")

    for op, count in counts.items():
        print(f"{op:25s} {count}")

    print("Total operator nodes:",
          sum(counts.values()))

print("\nSaved:", out)
