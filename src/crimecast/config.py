import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CRIMECAST_ROOT", ROOT))  # tests point this at a scratch folder
RAW, PROCESSED, REPORTS = DATA_ROOT / "data/raw", DATA_ROOT / "data/processed", DATA_ROOT / "reports"


def load(city: str = "sf") -> dict:
    return yaml.safe_load((ROOT / "config" / f"{city}.yaml").read_text())
