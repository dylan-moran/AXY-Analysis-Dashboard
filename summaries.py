from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt,welch

from src.tides import make_tide_windows
from src.app_helpers import selected_deployment




def _quantile(series: pd.Series, q: float) -> float:
    return float(series.quantile(q)) if series.notna().any() else np.nan


def summarize_deployment(df: pd.DataFrame, fs: float) -> dict:
    """NOT CURRENTLY USED. Create one summary dictionary for a processed deployment."""
    start = df["Timestamp"].iloc[0]
    end = df["Timestamp"].iloc[-1]
    return {
        "deployment_id": str(df["deployment_id"].iloc[0]),
        "shark_id": str(df["shark_id"].iloc[0]),
        "start_time": start,
        "end_time": end,
        "duration_hours": float((end - start).total_seconds() / 3600),
        "n_rows": int(len(df)),
        "n_magX": int(len(df["magX"].notna())),
        "sampling_rate_hz": float(fs),
        "has_depth": bool(df["Depth"].notna().any()),
        "has_temperature": bool(df["Temp"].notna().any()),
        "max_odba": float(df["ODBA"].max()),
        "min_odba": float(df["ODBA"].min()),
        "mean_odba": float(df["ODBA"].mean()),
        "sd_odba": float(df["ODBA"].std()),
        "p95_odba": _quantile(df["ODBA"], 0.95),
        "p05_odba": _quantile(df["ODBA"], 0.05),
        "max_vedba": float(df["VeDBA"].max()),
        "min_vedba": float(df["VeDBA"].min()),
        "mean_vedba": float(df["VeDBA"].mean()),
        "sd_vedba": float(df["VeDBA"].std()),
        "p95_vedba": _quantile(df["VeDBA"], 0.95),
        "p05_vedba": _quantile(df["VeDBA"], 0.05),
        "mean_jerk": float(df["jerk"].mean()),
        "sd_jerk": float(df["jerk"].std()),
        "p95_jerk": _quantile(df["jerk"], 0.95),
        "max_depth": float(df["Depth"].max()),
        "min_depth": float(df["Depth"].min()),
        "mean_depth": float(df["Depth"].mean()),
        "p95_depth": _quantile(df["Depth"], 0.95),
        "p05_depth": _quantile(df["Depth"], 0.05),
        "max_temp": float(df["Temp"].max()),
        "min_temp": float(df["Temp"].min()),
        "mean_temp": float(df["Temp"].mean()),
        "p05_temp": _quantile(df["Temp"], 0.05),
        "p95_temp": _quantile(df["Temp"], 0.95)
    }


def _add_tailbeat_medians(windows: pd.DataFrame, tailbeats: pd.DataFrame | None) -> pd.DataFrame:
    """Add median tailbeat frequency summaries to activity windows."""
    columns = ["tailbeat_windows", "tailbeat_valid_fraction", "tailbeat_freq_median", "tailbeat_freq_sd"]
    if windows.empty or tailbeats is None or tailbeats.empty:
        for column in columns:
            windows[column] = np.nan
        return windows

    tailbeats = tailbeats.copy()
    tailbeats["center_time"] = pd.to_datetime(tailbeats["center_time"])
    rows = []
    for row in windows.itertuples():
        within = tailbeats[
            (tailbeats["center_time"] >= row.start_time)
            & (tailbeats["center_time"] < row.end_time)
        ]
        frequency = within["tb_freq_median"].dropna()
        rows.append({
            "tailbeat_windows": len(within),
            "tailbeat_valid_fraction": float(within["tb_freq_median"].notna().mean()) if len(within) else np.nan,
            "tb_freq_median": float(frequency.median()) if not frequency.empty else np.nan,
            "tailbeat_freq_sd": float(frequency.std()) if len(frequency) > 1 else np.nan,
        })
    return pd.concat([windows.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def identify_low_activity_bouts(
    windows: pd.DataFrame,
    flag_col: str = "low_activity",
    min_duration_min: int = 10,
) -> pd.DataFrame:
    """Merge consecutive flagged windows into candidate bouts."""
    if windows.empty or flag_col not in windows:
        return pd.DataFrame()

    flagged = windows[windows[flag_col].fillna(False)].sort_values("start_time").copy()
    if flagged.empty:
        return pd.DataFrame()

    flagged["group"] = (flagged["start_time"] > flagged["end_time"].shift()).cumsum()
    rows = []
    for _, group in flagged.groupby("group"):
        duration = (group["end_time"].max() - group["start_time"].min()).total_seconds() / 60
        if duration >= min_duration_min:
            rows.append({
                "start_time": group["start_time"].min(),
                "end_time": group["end_time"].max(),
                "duration_min": duration,
                "n_windows": len(group),
                "median_odba": group["odba_median"].median(),
                "median_tailbeat_freq": group["tb_freq_median"].median(),
                "mean_depth": group["depth_mean"].mean(),
                "mean_temp": group["temp_mean"].mean(),
            })
    return pd.DataFrame(rows)


def tailbeat_for_window(window,fs=25,band=(0.2,3.0)):
    x=window["accY_rot"].to_numpy(dtype="float32")
    if len(x)<fs*10 or not np.isfinite(x).all():return np.nan,np.nan
    x=x-pd.Series(x).rolling(fs*2,center=True,min_periods=1).median().to_numpy()
    x=sosfiltfilt(butter(3,band,btype="bandpass",fs=fs,output="sos"),x)
    f,p=welch(x,fs=fs,nperseg=min(len(x),fs*10));valid=(f>=band[0])&(f<=band[1])
    return (float(f[valid][np.argmax(p[valid])]),float(np.sqrt(np.mean(x*x)))) if valid.any() else (np.nan,np.nan)

def summarize_activity_windows(df,window_sec=60,fs=25):
    metrics=["ODBA","VeDBA","Depth","Temp","pitch","roll","heading_mag","heading_tilt"]+[f"{kind}_acc{axis}" for kind in ("static","dynamic") for axis in "XYZ"]
    metrics=[c for c in metrics if c in df.columns];
    times=df["Timestamp"];
    start=times.iloc[0];
    step=pd.Timedelta(seconds=window_sec);
    rows=[];
    left=0
    while left<len(df):
        begin=start+((times.iloc[left]-start)//step)*step;
        end=begin+step;
        right=times.searchsorted(end,side="left");
        w=df.iloc[left:right]
        w=w.reset_index(drop=True)
        row={"start_time":begin,
             "end_time":end,
             **w[metrics].median().add_suffix("_median").to_dict(),
             **w[metrics].std().add_suffix("_std").to_dict(),
             **w[metrics].min().add_suffix("_min").to_dict(),
             **w[metrics].max().add_suffix("_max").to_dict()}
        heading=w['heading_tilt'].dropna()
        row["turning_angle_change_median"]=heading.diff().abs().median()
        row["tb_freq_hz"],row["tb_amplitude_rms"]=tailbeat_for_window(w,fs);
        depth=w["Depth"].dropna() if "Depth" in w else pd.Series(dtype=float)
        dt=w.loc[depth.index,"Timestamp"].diff().dt.total_seconds() if len(depth)>1 else pd.Series(dtype=float)
        row["vertical_velocity_m_s_median"]=(-depth.diff()/dt).median() if len(depth)>1 else np.nan
        row["depth_change_total"]=depth.iloc[-1]-depth.iloc[0] if len(depth)>1 else np.nan
        rows.append(row);
        left=right
    
    return pd.DataFrame(rows)