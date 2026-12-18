from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def detect_events_from_mask(mask: np.ndarray, t: np.ndarray, min_duration_s: float, merge_gap_s: float) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    groups: list[list[int]] = [[int(idx[0])]]
    for current in idx[1:]:
        if t[current] - t[groups[-1][-1]] <= merge_gap_s:
            groups[-1].append(int(current))
        else:
            groups.append([int(current)])
    events = []
    for group in groups:
        start, end = group[0], group[-1]
        if float(t[end] - t[start]) >= min_duration_s:
            events.append((start, end))
    return events


def detect_bursts(
    df: pd.DataFrame,
    method: str = "Upper quantile",
    quantile: float = 0.99,
    min_duration_s: float = 2.0,
    merge_gap_s: float = 30.0,
    fixed_threshold: float | None = None,
    factor: float = 3.0,
    depth_change_threshold: float = 3.0,
) -> tuple[pd.DataFrame, float]:
    score = df["VeDBA"].to_numpy(dtype=float)
    valid = np.isfinite(score)
    if not valid.any():
        return pd.DataFrame(columns=["Tag_ID", "burst_id", "start_time", "end_time", "peak_time", "duration_s", "peak_vedba", "mean_vedba", "mean_odba", "mean_jerk", "mean_depth", "mean_temp"]), np.nan
    if method == "Fixed VeDBA threshold":
        threshold = float(fixed_threshold if fixed_threshold is not None else np.nanmedian(score))
    elif method == "Baseline factor":
        threshold = float(np.nanquantile(score, 0.5) * factor)
    else:
        threshold = float(np.nanquantile(score[valid], quantile))
    if method == "large depth change":
        depth_change=df['5s_depth_change'] 
        valid= np.isfinite(depth_change)
        threshold=depth_change_threshold
        mask=valid & (depth_change > depth_change_threshold)
    else:
        mask = valid & (score > threshold)
    events = detect_events_from_mask(mask, df["t"].to_numpy(dtype=float), min_duration_s, merge_gap_s)
    rows = []
    for event_id, (start, end) in enumerate(events, start=1):
        sub = df.iloc[start : end + 1]
        peak_idx = int(sub["VeDBA"].idxmax())
        peak_position = int(df.index.get_loc(peak_idx))
        row = {
            "burst_id": event_id,
            "start_idx": start,
            "end_idx": end,
            "start_time": sub["Timestamp"].iloc[0],
            "end_time": sub["Timestamp"].iloc[-1],
            "peak_time": df["Timestamp"].iloc[peak_position],
            "duration_s": float(sub["t"].iloc[-1] - sub["t"].iloc[0]),
            "peak_vedba": float(sub["VeDBA"].max()),
            "mean_vedba": float(sub["VeDBA"].mean()),
            "mean_odba": float(sub["ODBA"].mean()),
            "mean_depth": float(sub["Depth"].mean()),
            "mean_temp": float(sub["Temp"].mean()),
        }
        if "abs_delta_heading_deg" in sub.columns:
            row["mean_abs_delta_heading_deg"] = float(sub["abs_delta_heading_deg"].mean())
            row["max_abs_delta_heading_deg"] = float(sub["abs_delta_heading_deg"].max())
        rows.append(row)
    columns = ["deployment_id", "shark_id", "burst_id", "start_idx", "end_idx", "start_time", "end_time", "peak_time", "duration_s", "peak_vedba", "mean_vedba", "mean_odba", "mean_depth", "mean_temp"]
    return pd.DataFrame(rows, columns=columns), threshold


def detect_tailbeat_peaks(signal: pd.Series | np.ndarray, fs: float, smooth_sigma: float = 2.0, min_period_s: float = 0.25, prominence: float | None = None):
    x = pd.Series(signal, dtype=float).interpolate(limit_direction="both").to_numpy()
    if len(x) == 0 or not np.isfinite(x).any():
        return np.array([], dtype=int), x, {}
    x = np.nan_to_num(x, nan=float(np.nanmedian(x)))
    smooth = gaussian_filter1d(x, sigma=smooth_sigma)
    if prominence is None:
        prominence = 0.5 * float(np.nanstd(smooth))
    peaks, properties = find_peaks(smooth, distance=max(1, int(fs * min_period_s)), prominence=prominence)
    return peaks, smooth, properties


def tailbeat_frequency(peaks: np.ndarray, fs: float, timestamps: pd.Series | None = None) -> pd.DataFrame:
    if len(peaks) < 2:
        return pd.DataFrame(columns=["peak_idx", "Timestamp", "period_s", "freq_hz"])
    intervals = np.diff(peaks) / float(fs)
    valid = intervals > 0
    intervals = intervals[valid]
    if len(intervals) == 0:
        return pd.DataFrame(columns=["peak_idx", "Timestamp", "period_s", "freq_hz"])
    peak_indices = peaks[1:][valid]
    out = pd.DataFrame({"peak_idx": peak_indices, "period_s": intervals, "freq_hz": 1.0 / intervals})
    if timestamps is not None:
        out["Timestamp"] = pd.to_datetime(timestamps.iloc[peak_indices].to_numpy())
    return out


def summarize_tailbeat_windows(df: pd.DataFrame, fs: float, axis_col: str, window_s: float = 20, step_s: float = 5, min_period_s: float = 0.25, smooth_sigma: float = 2.0) -> pd.DataFrame:
    rows = []
    start = float(df["t"].min())
    stop = float(df["t"].max())
    while start + window_s <= stop:
        w = df[(df["t"] >= start) & (df["t"] < start + window_s)]
        if len(w) >= max(5, int(fs)) and axis_col in w.columns:
            peaks, smooth, _ = detect_tailbeat_peaks(w[axis_col], fs, smooth_sigma, min_period_s)
            tb = tailbeat_frequency(peaks, fs)
            rows.append({
                "deployment_id": str(df["deployment_id"].iloc[0]),
                "shark_id": str(df["shark_id"].iloc[0]),
                "start_time": w["Timestamp"].iloc[0],
                "end_time": w["Timestamp"].iloc[-1],
                "center_time": w["Timestamp"].iloc[len(w) // 2],
                "tb_peak_count": int(len(peaks)),
                "tb_freq_mean": float(tb["freq_hz"].mean()) if not tb.empty else np.nan,
                "tb_freq_median": float(tb["freq_hz"].median()) if not tb.empty else np.nan,
                "tb_freq_sd": float(tb["freq_hz"].std()) if len(tb) > 1 else np.nan,
                "tb_amp_mean": float(np.mean(smooth[peaks])) if len(peaks) else np.nan,
                "vedba_mean": float(w["VeDBA"].mean()),
                "odba_mean": float(w["ODBA"].mean()),
                "jerk_mean": float(w["jerk"].mean()),
                "depth_mean": float(w["Depth"].mean()),
                "temp_mean": float(w["Temp"].mean()),
            })
        start += step_s
    columns = ["deployment_id", "shark_id", "start_time", "end_time", "center_time", "tb_peak_count", "tb_freq_median", "tb_freq_sd", "tb_amp_mean", "vedba_mean", "odba_mean", "jerk_mean", "depth_mean", "temp_mean"]
    return pd.DataFrame(rows, columns=columns)

