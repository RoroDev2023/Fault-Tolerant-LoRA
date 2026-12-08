"""Step 15d Task 4a margin comparison and the controls table (standard library only; runs in the main .venv)."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fault_lora.evaluation import inkling2_damage as D  # noqa: E402
from fault_lora.evaluation import inkling2_hpc_tasks as T  # noqa: E402


def margins(values, labels):
    return {"margins": values, "predictions": [1 if m > 0 else 0 for m in values], "labels": labels}


class MarginTests(unittest.TestCase):
    def test_flips_and_shifts(self):
        clean = margins([2.0, -1.0, 0.5, -3.0], [1, 1, 0, 0])        # right, wrong, wrong, right
        faulty = margins([-1.0, 1.0, 0.5, -2.0], [1, 1, 0, 0])       # wrong, right, wrong, right
        c = D.compare_margins(clean, faulty)
        self.assertEqual((c["flips_right_to_wrong"], c["flips_wrong_to_right"], c["prediction_changes"]), (1, 1, 2))
        self.assertAlmostEqual(c["mean_margin_shift"], (-3.0 + 2.0 + 0.0 + 1.0) / 4)
        self.assertAlmostEqual(c["mean_abs_margin_shift"], (3.0 + 2.0 + 0.0 + 1.0) / 4)
        self.assertAlmostEqual(c["mean_shift_toward_label"], (-3.0 + 2.0 - 0.0 - 1.0) / 4)
        self.assertEqual((c["accuracy_clean"], c["accuracy_faulty"]), (0.5, 0.5))
        with self.assertRaises(ValueError):
            D.compare_margins(clean, margins([1.0, 1.0, 1.0, 1.0], [0, 1, 0, 0]))

    def test_missing_margins_are_listed(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        base = tmp / "inkling2"
        for name in T.TEST_SETS:
            (base / "clean").mkdir(parents=True, exist_ok=True)
            (base / "clean" / f"margins_{name}.json").write_text(json.dumps(margins([1.0, -1.0], [1, 0])))
        (base / "clean" / "clean_eval.json").write_text(json.dumps({"accuracy": {n: 1.0 for n in T.TEST_SETS}}))
        t = T.task(0)
        run = base / "faults" / T.task_name(t)
        run.mkdir(parents=True)
        (run / T.RESULT_FILE).write_text(json.dumps({"task": t, "accuracy": {n: 0.5 for n in T.TEST_SETS},
                                                     "pattern_totals": {"faults": 7}}))
        collected = D.table_rows(tmp)
        self.assertEqual(collected["missing_margins"], [T.task_name(t)])
        for name in T.TEST_SETS:
            (run / f"margins_{name}.json").write_text(json.dumps(margins([-1.0, -1.0], [1, 0])))
        collected = D.table_rows(tmp)
        self.assertEqual(collected["missing_margins"], [])
        row = next(r for r in collected["rows"] if r["setting"] == T.setting_label(t))
        self.assertEqual(row[f"flips_right_to_wrong_{T.TEST_SETS[0]}"], 1)
        self.assertIsNone(row["reach_all_match"])                    # no 03c reach.json yet
        self.assertIn("| clean |", D.format_table(collected))


if __name__ == "__main__":
    unittest.main()
