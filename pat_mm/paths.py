"""Central project paths. Override the root with the PAT_MM_ROOT environment variable."""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(os.environ.get("PAT_MM_ROOT", Path(__file__).resolve().parent.parent))
CONFIGS = ROOT / "configs"
DATA_RAW = ROOT / "data_raw"
NHANES_RAW = DATA_RAW / "nhanes_2013"
PHYSIONET_RAW = DATA_RAW / "physionet_minute"
PAT_DEMO_RAW = DATA_RAW / "pat_demo"
DATA_PROC = ROOT / "data_proc"
OUTPUTS = ROOT / "outputs"
WEIGHTS = ROOT / "weights"


def ensure_dirs() -> None:
    for p in (NHANES_RAW, PHYSIONET_RAW, PAT_DEMO_RAW, DATA_PROC, OUTPUTS, WEIGHTS):
        p.mkdir(parents=True, exist_ok=True)
