"""Offline checks for the Inkling 2 Mini budget estimate (Step 15a) and its committed inventory."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fault_lora.memory import fault_rate_estimate as base
from fault_lora.memory.inventory_fault_rate import INVENTORIES, inventory_models, main, requested_model

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = json.loads((ROOT / INVENTORIES["inkling2-mini"]).read_text())


class InventoryTests(unittest.TestCase):
    def test_group_totals_add_up(self):
        groups = INVENTORY["group_totals"]
        self.assertEqual(sum(groups.values()), INVENTORY["total_params"])
        self.assertEqual(INVENTORY["total_params"] - groups["vision_tower"] - groups["multimodal_projector"], INVENTORY["text_path_params"])
        self.assertEqual(sum(INVENTORY["loop_split_text_path"].values()), INVENTORY["text_path_params"])

    def test_default_scope_is_attention_experts_router(self):
        scope = INVENTORY["budget_scopes"]["text_matrices"]
        groups = INVENTORY["group_totals"]
        self.assertEqual(set(scope["components"]), {"attention_projections", "moe_experts", "moe_router", "dense_mlp"})
        for name, item in scope["components"].items():
            self.assertEqual(item["num_weights"], groups[name])
        self.assertEqual(scope["num_weights"], sum(c["num_weights"] for c in scope["components"].values()))

    def test_loop_structure(self):
        self.assertEqual(INVENTORY["loop"], {"loop_layer_index_start": 6, "loop_layer_index_end": 18, "loop_num_passes": 3, "total_layer_visits": 48})


class InventoryBudgetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ("scripts/estimate_fault_rate.py", "src/fault_lora/memory/fault_rate_estimate.py",
                     "configs/fault_rate_estimate.json", INVENTORIES["inkling2-mini"]):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text((ROOT / name).read_text())

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            report = main(self.root, list(argv))
        return report, out.getvalue()

    def test_cells_fit_and_separate_scopes(self):
        report, text = self.run_main("--model", "inkling2-mini", "--budget-mb", "1024")
        info = report["budget_independent"]
        n = INVENTORY["budget_scopes"]["text_matrices"]["num_weights"]
        self.assertEqual(info["num_weights"], n)
        self.assertIsNone(info["fault_probabilities"][0]["average_fault_occupancy"])
        self.assertEqual({row["bits_per_cell"]: row["cells_needed"] for row in info["storage"]},
                         {1: 4 * n, 2: 2 * n, 3: -(-4 * n // 3), 4: n})
        self.assertFalse(any(row["fits"] for row in report["budgets"]["1024"]))
        by = {(row["budget_meaning"], row["bits_per_cell"]): row["fits"] for row in report["budgets"]["4096"]}
        self.assertEqual([by[("slc-area", b)] for b in (1, 2, 3, 4)], [False, False, True, True])
        self.assertFalse(any(by[("capacity", b)] for b in (1, 2, 3, 4)))
        separate = info["separately_reported"]
        self.assertEqual(set(separate), {"token_embedding", "lm_head", "other_text_matrices", "scope_plus_embedding_and_lm_head"})
        self.assertEqual(separate["scope_plus_embedding_and_lm_head"]["num_weights"],
                         n + separate["token_embedding"]["num_weights"] + separate["lm_head"]["num_weights"])
        self.assertEqual(info["inventory"]["revision"], INVENTORY["revision"])
        self.assertIn("Reported separately", text)
        self.assertTrue((self.root / "results/fault-rate-estimate-inkling2-mini-1024mb/report.txt").exists())

    def test_module_state_is_restored_and_other_models_untouched(self):
        before = (base.MODELS, base.load_model_source, base.build_report, base.render)
        self.run_main("--model", "inkling2-mini", "--budget-mb", "2")
        with self.assertRaises(ValueError):
            self.run_main("--model", "inkling2-mini", "--num-weights", "5")
        self.assertEqual((base.MODELS, base.load_model_source, base.build_report, base.render), before)
        self.assertNotIn("inkling2-mini", base.MODELS)
        with inventory_models():
            self.assertIn("inkling2-mini", base.MODELS)
        custom, _ = self.run_main("--model", "custom", "--num-weights", "1000", "--budget-mb", "2")
        self.assertNotIn("separately_reported", custom["budget_independent"])

    def test_requested_model(self):
        self.assertEqual(requested_model(["--budget-mb", "2", "--model", "inkling2-mini"]), "inkling2-mini")
        self.assertEqual(requested_model(["--model=resnet18"]), "resnet18")
        self.assertIsNone(requested_model([]))


if __name__ == "__main__":
    unittest.main()
