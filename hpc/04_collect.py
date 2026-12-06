"""Stage 3c, last step: merge every finished array task into one CSV and a mean +/- SD summary.

  python hpc/04_collect.py                 # $RESULTS_DIR from hpc/cluster.env's environment, or --results-dir
  python hpc/04_collect.py --partial       # also report incomplete settings (as "incomplete", no numbers)

Writes $RESULTS_DIR/inkling2/summary/{tasks.csv, summary.csv, summary.json, summary.md}. Refuses (exit 2) to
summarize while any setting is missing one of its 5 patterns, unless --partial. Standard library only.

Reads $RESULTS_DIR/inkling2/faults/<task>/result.json, written by 03b_eval (or the deprecated 03_faults). A 03b
result must still match $RESULTS_DIR/inkling2/patterns/<task>/record.json from 03a (pattern digest, passed
audit), otherwise it refuses (exit 2).
"""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fault_lora.evaluation.inkling2_hpc_tasks import IncompleteSettings, collect, pattern_records, task_grid  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", default=os.environ.get("RESULTS_DIR"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args(argv)
    if not args.results_dir:
        parser.error("set RESULTS_DIR or pass --results-dir")
    try:
        summary, table, count = collect(args.results_dir, partial=args.partial)
    except IncompleteSettings as error:
        print(f"{error}\n(tasks.csv was written; rerun the missing array indices, or use --partial)", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    records = pattern_records(Path(args.results_dir) / "inkling2")
    print(f"{count} of {len(task_grid())} tasks found; {len(records)} 03a pattern records\n")
    print(table)
    if summary["incomplete"]:
        print("Incomplete:\n  " + "\n  ".join(summary["incomplete"]))
    print(f"Written to {Path(args.results_dir) / 'inkling2' / 'summary'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
