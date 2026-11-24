"""Step 14b analysis: LoRA with and without BN recalibration at the CTT conditions, transfer, controls (reads saved runs only)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fault_lora.evaluation.device_lora_controls import main


if __name__ == "__main__":
    main(PROJECT_ROOT)
