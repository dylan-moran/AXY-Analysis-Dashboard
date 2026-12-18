from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import DISPLAY_TIMEZONE, INPUT_TIMEZONE, METADATA_FILE


CANONICAL_ALIASES = {
    "accX": ["accX", "AccX", "Acc_X", "X", "x", "Ax", "A_x", "AccelX", "Acceleration X"],
    "accY": ["accY", "AccY", "Acc_Y", "Y", "y", "Ay", "A_y", "AccelY", "Acceleration Y"],
    "accZ": ["accZ", "AccZ", "Acc_Z", "Z", "z", "Az", "A_z", "AccelZ", "Acceleration Z"],
    "magX": ["magX", "MagX", "MAGX", "Mx", "M_x", "Mag_X", "Magnetic X", "Compass", "Heading"],
    "magY": ["magY", "MagY", "MAGY", "My", "M_y", "Mag_Y", "Magnetic Y"],
    "magZ": ["magZ", "MagZ", "MAGZ", "Mz", "M_z", "Mag_Z", "Magnetic Z"],
    "Depth": ["Depth", "depth", "Depth_m", "Depth (m)", "Pressure", "Press. (mBar)", "Press_mBar", "Pressure (mBar)"],
    "Temp": ["Temp", "TempC", "Temperature", "WaterTemp", "Temp. (°C)", "Temp. (?C)"],
    "TagID": ["TagID", "Tag ID", "Tag", "ID"],
}


def deployment_id_from_path(path: Path) -> str:
    return path.stem


def list_deployment_files(data_dir: Path) -> list[Path]:
    extensions = {".csv", ".txt", ".tsv",".parquet"}
    return sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )


def file_signature(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _read_with_separator(path: Path, sep: str | None = None, **kwargs) -> pd.DataFrame:
    kwargs.setdefault("on_bad_lines", "warn")
    if sep is not None:
        return pd.read_csv(path, sep=sep, engine="python", **kwargs)
    return pd.read_csv(path, sep=None,engine="python", **kwargs)


def read_flexible_csv(path: Path) -> pd.DataFrame:
    # AXY files can contain millions of rows and more columns than are needed
    # for this analysis. Read the header first, then restrict the full read to
    # recognized sensor/time columns to avoid a large temporary float64 array.
    errors = []
    for sep in [None, ",", "\t", ";"]:
        try:
            header = _read_with_separator(path, sep, nrows=0)
            keep = _columns_needed_for_analysis(header.columns)
            df = _read_with_separator(path, sep, usecols=keep,nrows=1000)
            if len(df.columns) >= 3:
                return df
        except Exception as exc:  # pragma: no cover - only used for malformed inputs
            errors.append(str(exc))
    raise ValueError(f"Could not read {path.name} as a delimited file. {errors[-1] if errors else ''}")


def _columns_needed_for_analysis(columns: Iterable) -> list:
    names = list(columns)
    normalized = {str(c).strip().lower(): c for c in names}
    keep = []
    aliases = [alias for values in CANONICAL_ALIASES.values() for alias in values]
    aliases_lower = {alias.strip().lower() for alias in aliases}
    for name in names:
        key = str(name).strip().lower()
        if key in aliases_lower or key in {"timestamp", "datetime", "date_time", "datetimeutc", "date", "day", "time"}:
            keep.append(name)
    # Preserve a minimum viable read if the file uses an unusual header.
    return keep if len(keep) >= 3 else names


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    original = {str(c).strip().lower(): c for c in df.columns}
    rename: dict = {}
    for canonical, aliases in CANONICAL_ALIASES.items():
        for alias in aliases:
            if alias.strip().lower() in original:
                rename[original[alias.strip().lower()]] = canonical
                break
    return df.rename(columns=rename)


def parse_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cols = {str(c).strip().lower(): c for c in out.columns}
    timestamp_col = next(
        (cols[k] for k in ["timestamp", "datetime", "date_time", "datetimeutc"] if k in cols),
        None,
    )
    if timestamp_col is not None:
        raw = out[timestamp_col]
    else:
        date_col = next((v for k, v in cols.items() if k in {"date", "day"} or "date" in k), None)
        time_col = next((v for k, v in cols.items() if k == "time" or k.endswith(" time")), None)
        if date_col is None or time_col is None:
            raise ValueError("Could not find a timestamp column or Date + Time columns.")
        raw = out[date_col].astype(str) + " " + out[time_col].astype(str)

    parsed = pd.to_datetime(raw, errors="coerce",dayfirst=True, format="mixed") #,format = "%m-%d-%Y %H:%M:%S.%f"
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("UTC")
    elif pd.api.types.is_datetime64_dtype(parsed):
        parsed = parsed.dt.tz_localize(INPUT_TIMEZONE, nonexistent="NaT", ambiguous="NaT").dt.tz_convert("UTC")
    else:
        # Mixed timezone formats are normalized by pandas when utc=True.
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
    out["Timestamp_UTC"] = parsed
    out["Timestamp"] = parsed.dt.tz_convert(DISPLAY_TIMEZONE)
    return out


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["accX", "accY", "accZ", "magX", "magY", "magZ", "Depth", "Temp"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce", downcast="float")
    return out


def read_and_standardize_deployment(path: Path) -> pd.DataFrame:
    df = read_flexible_csv(path)
    df = rename_columns(df)
    df = parse_timestamp(df)
    df = coerce_numeric(df)
    required = ["accX", "accY", "accZ", "Timestamp"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")
    df = df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)
    df["deployment_id"] = deployment_id_from_path(path)
    return df




def estimate_sampling_rate(df: pd.DataFrame) -> tuple[float, str]:
    seconds = df["Timestamp"].diff().dt.total_seconds().dropna()
    seconds = seconds[(seconds > 0) & np.isfinite(seconds)]
    if seconds.empty:
        first = df["Timestamp"].iloc[0]
        repeats = int((df["Timestamp"] == first).sum())
        if repeats > 1:
            return float(repeats), "WARNING: timestamps are repeated; sampling rate estimated from repeated timestamp count."
        raise ValueError("No valid positive timestamp intervals were found.")
    median_dt = float(seconds.median())
    sr = 1.0 / median_dt
    return sr, f"Estimated from median timestamp interval ({median_dt:.6g} s)."


def repair_time_axis(df: pd.DataFrame, fs: float) -> pd.DataFrame:
    out = df.copy()
    diffs = out["Timestamp"].diff().dt.total_seconds()
    positive_fraction = float((diffs > 0).mean())
    if positive_fraction < 0.1:
        t0 = out["Timestamp"].iloc[0]
        out["Timestamp"] = t0 + pd.to_timedelta(np.arange(len(out)) / fs, unit="s")
        out["Timestamp_UTC"] = out["Timestamp"].dt.tz_convert("UTC")
    t = (out["Timestamp"] - out["Timestamp"].iloc[0]).dt.total_seconds()
    out["t"] = t
    return out


def load_metadata_file() -> pd.DataFrame:
    path = Path(METADATA_FILE)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found. Process deployments first to create {path}.")
    metadata = pd.read_csv(path)
    return metadata

def read_selected_metadata(selected) -> pd.DataFrame:
    metadata = load_metadata_file()
    if selected.stem not in metadata["deployment_id"].values:
        raise ValueError(f"Deployment {selected.stem} not found in metadata file: {METADATA_FILE}.")
    return metadata["deployment_id" == selected.stem].iloc[0]




def json_dump(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

