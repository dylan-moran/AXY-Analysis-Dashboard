from __future__ import annotations

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SHARK_DATA_DIR", PROJECT_DIR / "data" / "raw"))
CACHE_DIR = Path(os.environ.get("SHARK_CACHE_DIR", PROJECT_DIR / "data" / "cache"))
METADATA_FILE = Path(os.environ.get("SHARK_METADATA_FILE", PROJECT_DIR / "data" / "metadata" / "deployment_metadata.csv"))

INPUT_TIMEZONE = os.environ.get("SHARK_INPUT_TIMEZONE", "UTC")
DISPLAY_TIMEZONE = os.environ.get("SHARK_DISPLAY_TIMEZONE", "America/Los_Angeles")

DEFAULTS = {
    "lowpass_cutoff_hz": 0.2,
    "burst_method": "Upper quantile",
    "burst_quantile": 0.98,
    "min_burst_duration_s": 3.0,
    "merge_gap_s": 30.0,
    "tailbeat_axis": "accY_dyn",
    "tailbeat_min_period_s": 0.25,
    "tailbeat_smooth_sigma": 2.0,
    "tailbeat_window_s": 20.0,
    "tailbeat_step_s": 5.0,
}


METADATA_COLUMNS=["deployment_id",
                  "species",
                  "start_time",
                  "end_time",
                  "n_rows",
                  "sampling_frequency",
                  "duration_hours"]


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)






