"""Step 14b: LoRA recovery on Step 14a CTT bases (faulty and BN-recalibrated faulty), plus unseen-pattern transfer."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fault_lora.training.device_recovery_matrix import main


if __name__ == "__main__":
    main(PROJECT_ROOT)
