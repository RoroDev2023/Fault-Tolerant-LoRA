#!/usr/bin/env python3
"""Check whether removing SCALE-Sim's buffer-line rounding removes the weight-reload stalls.

SCALE-Sim tracks each read buffer in "lines" of ceil(buffer elements / 100) elements and
treats a whole number of lines as resident. With 64 KiB buffers that is 50 lines of 656 =
32,800 elements for a 32,768-element active half, so its chunk edges land inside the
array's 4,096-weight folds (see aligned_lines/README.md). ../patches/aligned-lines.patch
adds SCALESIM_ALIGNED_LINES=1, which picks the largest line size that divides the buffer
halves exactly. This script runs the same workload with the switch off ("rounded",
upstream behaviour) and on ("aligned") and reports cycles, stalls and weight reloads.

Example, from the repository root, with a SCALE-Sim checkout that has the patch applied:
  PYTHONPATH=/path/to/SCALE-Sim python hardware_sim/scalesim/benchmark/aligned_lines_test.py \
      --layers layer4.0.conv2 --sram-kb 64
"""
import argparse
import configparser
import csv
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "aligned_lines"


def read_rows(directory, name):
    reports = list(Path(directory).rglob(name))
    if len(reports) != 1:
        raise FileNotFoundError(f"Expected one {name} under {directory}, found {reports}")
    with reports[0].open(newline="") as f:
        return [{k.strip(): v.strip() for k, v in row.items() if k and k.strip()} for row in csv.DictReader(f)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DATA / "ws64x64_64k_bw160.cfg"))
    p.add_argument("--workload", default=str(DATA / "original_gemm.csv"))
    p.add_argument("--layers", nargs="*", help="layer names to run (default: every layer in the workload)")
    p.add_argument("--sram-kb", type=int, nargs="+", default=[64], help="ifmap, filter and ofmap SRAM size each (KiB)")
    p.add_argument("--modes", nargs="+", default=["rounded", "aligned"], choices=["rounded", "aligned"])
    p.add_argument("--out", default="results/hardware_sim/scalesim_aligned_lines")
    p.add_argument("--tag", default="run", help="name for this batch of runs")
    p.add_argument("--layout", help="SCALE-Sim layout file (default: layouts/conv_nets/test.csv in the SCALE-Sim checkout;"
                                    " unused while custom layouts are off)")
    args = p.parse_args()

    import scalesim as scalesim_pkg
    from scalesim.scale_sim import scalesim

    layout = args.layout or str(Path(scalesim_pkg.__file__).resolve().parents[1] / "layouts/conv_nets/test.csv")

    with open(args.workload, newline="") as f:
        lines = f.read().splitlines()
    header, body = lines[0], [line for line in lines[1:] if line.strip()]
    if args.layers:
        body = [line for line in body if line.split(",")[0].strip() in args.layers]
        missing = set(args.layers) - {line.split(",")[0].strip() for line in body}
        if missing:
            raise KeyError(f"not in workload: {sorted(missing)}")
    weights = {line.split(",")[0].strip(): int(line.split(",")[2]) * int(line.split(",")[3]) for line in body}

    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    topo = out / "topology.csv"
    topo.write_text("\n".join([header] + body) + "\n")
    print(f"{len(body)} layer(s), {sum(weights.values()):,} weights", flush=True)

    summary, per_layer = [], []
    for kb in args.sram_kb:
        for mode in args.modes:
            os.environ["SCALESIM_ALIGNED_LINES"] = "1" if mode == "aligned" else "0"
            name = f"{mode}_{kb}k"
            run_dir = out / name
            run_dir.mkdir(parents=True, exist_ok=True)
            c = configparser.ConfigParser()
            c.read(args.config)
            c["general"]["run_name"] = name
            for key in ("ifmapsramszkb", "filtersramszkb", "ofmapsramszkb"):
                c["architecture_presets"][key] = str(kb)
            cfg = run_dir / "config.cfg"
            with cfg.open("w") as f:
                c.write(f)
            start = time.time()
            sim = scalesim(save_disk_space=True, verbose=False, config=str(cfg), topology=str(topo),
                           layout=layout, input_type_gemm=True)
            sim.run_scale(top_path=str(run_dir))
            seconds = time.time() - start
            comp = read_rows(run_dir, "COMPUTE_REPORT.csv")
            acc = read_rows(run_dir, "DETAILED_ACCESS_REPORT.csv")
            totals = {"total_cycles": 0, "stall_cycles": 0, "dram_filter_reads": 0}
            for (layer, w), cr, ar in zip(weights.items(), comp, acc):
                total, stall = int(cr["Total Cycles"]), int(cr["Stall Cycles"])
                reads = int(float(ar["DRAM Filter Reads"]))
                per_layer.append({"mode": mode, "sram_kb": kb, "layer": layer, "weights": w, "total_cycles": total,
                                  "stall_cycles": stall, "compute_cycles": total - stall, "dram_filter_reads": reads,
                                  "weight_loads": round(reads / w, 2)})
                totals["total_cycles"] += total
                totals["stall_cycles"] += stall
                totals["dram_filter_reads"] += reads
            row = {"mode": mode, "sram_kb": kb, "layers": len(body), **totals,
                   "compute_cycles": totals["total_cycles"] - totals["stall_cycles"],
                   "stall_share": round(totals["stall_cycles"] / totals["total_cycles"], 4),
                   "weight_loads": round(totals["dram_filter_reads"] / sum(weights.values()), 2),
                   "seconds": round(seconds, 1)}
            summary.append(row)
            print(f"{name:12s} total={row['total_cycles']:>11,} stall={row['stall_cycles']:>11,} "
                  f"({row['stall_share']:.1%}) weights loaded {row['weight_loads']}x  [{seconds:.0f}s]", flush=True)

    for fname, rows in (("summary.csv", summary), ("per_layer.csv", per_layer)):
        with (out / fname).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Saved", out / "summary.csv", "and", out / "per_layer.csv")


if __name__ == "__main__":
    main()
