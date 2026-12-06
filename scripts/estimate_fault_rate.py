"""Step 13a: estimate a cell fault probability from an on-chip memory budget (analytic; trains and reruns nothing).

--model inkling2-mini (Step 15a) reads its weight count from configs/inkling2_mini_inventory.json;
every other model runs fault_lora.memory.fault_rate_estimate.main unchanged.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fault_lora.memory.inventory_fault_rate import main


if __name__ == "__main__":
    main(PROJECT_ROOT)
