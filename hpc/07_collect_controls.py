"""Step 15d: one table over clean, the 03b grid, the controls (05) and perplexity / drift (06). Standard library only.

  python hpc/07_collect_controls.py [--results-dir DIR]

Columns: setting, faults reached the model (live expert elements differing from the clean decode, and whether that
equals the expected count tensor by tensor), relative Frobenius error, SST-2 val/test accuracy, prediction flips vs
clean (right->wrong / wrong->right), mean margin shift and shift toward the label, WikiText-2 perplexity, hidden-state
cosine. Writes $RESULTS_DIR/inkling2/summary/controls_table.{md,csv,json}. Lists every run whose per-example margins are
missing (those need a rerun of their stage) and prints Task 3 from weight_stats/weight_stats.json when present.
"""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fault_lora.evaluation import inkling2_damage as D  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", default=os.environ.get("RESULTS_DIR"))
    args = parser.parse_args(argv)
    if not args.results_dir:
        parser.error("set RESULTS_DIR or pass --results-dir")
    collected = D.table_rows(args.results_dir)
    table = D.format_table(collected)
    out = D.write_outputs(args.results_dir, collected, table)
    print(table)
    if collected["missing_margins"]:
        print("Missing per-example margins (rerun these):\n  " + "\n  ".join(collected["missing_margins"]))
    weight = collected["weight_stats"]
    if weight:
        clean = weight["clean"]["overall"]
        print(f"\nTask 3 ({weight['units']}): clean mean |w| {clean['mean_abs_w']:.6g}, RMS {clean['rms_w']:.6g}")
        print("| layer | mean |w| | RMS | " + " | ".join(f"{n}: rel. Frob / change per fault ÷ mean |w|" for n in weight["patterns"]) + " |")
        print("|---:|---:|---:|" + "---|" * len(weight["patterns"]))
        for layer in list(weight["clean"]["by_layer"]) + ["overall"]:
            c = weight["clean"]["overall"] if layer == "overall" else weight["clean"]["by_layer"][layer]
            cells = []
            for value in weight["patterns"].values():
                p = value["overall"] if layer == "overall" else value["by_layer"][layer]
                cells.append(f"{p['relative_frobenius_error']:.4g} / {p['mean_abs_change_per_fault_over_mean_abs_w']:.3g}")
            print(f"| {layer} | {c['mean_abs_w']:.4g} | {c['rms_w']:.4g} | " + " | ".join(cells) + " |")
    else:
        print("\nTask 3: weight_stats/weight_stats.json not found (run hpc/03d_weight_stats.sbatch)")
    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
