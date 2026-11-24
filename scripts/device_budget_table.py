"""Step 14a budget table: budget + model + device -> cells needed, bits per cell that fit, cell fault probability (analytic)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fault_lora.memory.device_budget import main


if __name__ == "__main__":
    main(PROJECT_ROOT)
