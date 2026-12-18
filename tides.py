from pathlib import Path

import numpy as np
import pandas as pd
import requests as req
import streamlit as st
from src.config import METADATA_FILE

"""API information"""
"""https://api.tidesandcurrents.noaa.gov/api/prod/"""

"""Response info"""
"""https://api.tidesandcurrents.noaa.gov/api/dev/responseHelp.html"""

def noaa_time(value):
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("America/Los_Angeles")
    return timestamp.tz_convert("UTC").strftime("%Y%m%d %H:%M")


def get_tides(START_DT: str, END_DT: str) -> pd.DataFrame:
    """Fetch tides from NOAA API"""
    start=noaa_time(START_DT)
    end=noaa_time(END_DT)
    params = {
        "product": "water_level",
        "begin_date": start,
        "end_date": end,
        "station": "9413450",
        "datum": "MLLW",
        "time_zone": "gmt",
        "format": "json",
        "units": "english",
        }
    url = f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
    response = req.get(url,params=params, timeout=30)
    data= response.json()
    if data.get("data"):
        df = pd.DataFrame(data["data"])
        df["t"] = pd.to_datetime(df["t"])
        df.rename(columns={"t": "Timestamp", "v": "water_level","s":"water_level_sd","f":"flags","q":"quality"}, inplace=True)
        return df
    if data.get("error"):
        raise ValueError(f"Error fetching tides: {data['error']}")


def make_tide_windows(tides_df):
    tides = tides_df.copy()
    tides["Timestamp"] = pd.to_datetime(tides["Timestamp"], utc=True)
    tides = tides.sort_values(["deployment_id", "Timestamp"])
    tides["window_start"] = tides["Timestamp"]
    tides["window_end"] = tides.groupby("deployment_id")["Timestamp"].shift(-1)
    return tides.dropna(subset=["window_end"])


def summarize_sharkwindows_by_tides(shark_df: pd.DataFrame, tides_df: pd.DataFrame):
    shark = shark_df.copy()
    shark["deployment_id"] = shark["deployment_id"].astype(str).str.strip()
    shark["Timestamp"] = pd.to_datetime(shark["Timestamp"],utc=True,errors="coerce")

    tides = tides_df.copy()
    tides["deployment_id"] = shark["deployment_id"].astype(str).str.strip()
    tides["Timestamp"] = pd.to_datetime(tides["Timestamp"],utc=True,errors="coerce")

    windows = make_tide_windows(tides)
    summary_frames = []

    # SUMMARIZE METRICS OVER EACH TIDE WINDOW FOR EACH DEPLOYMENT
    for deployment_id, tide_windows in windows.groupby("deployment_id"):
        shark_deployment = shark[shark["deployment_id"].astype(str).str.strip() == str(deployment_id).strip()].copy()
        if shark_deployment.empty:
            continue
        assigned = pd.merge_asof(
            shark_deployment.sort_values("Timestamp"),
            tide_windows[["window_start", "window_end"]].sort_values("window_start"),
            left_on="Timestamp",
            right_on="window_start",
            direction="backward",
        )
        assigned = assigned[assigned["Timestamp"] < assigned["window_end"]]
        new_rows = assigned.groupby(["deployment_id", "window_start", "window_end"],as_index=False,
                                    ).agg(odba_mean=("ODBA", "mean"),
                                          odba_median=("ODBA", "median"),
                                          odba_sd=("ODBA","std"),
                                          vedba_mean=("VeDBA", "mean"),
                                          vedba_median=("VeDBA", "median"),
                                          vedba_sd=("VeDBA","std"),
                                          depth_mean=("Depth", "mean"),
                                          depth_sd=("Depth","std"),
                                          temp_mean=("Temp", "mean"))
        st.info("new rows calculated")
        summary_frames.append(new_rows)

    # summary_frames is a list, which we concatenate into a dataframe here
    summaries = (pd.concat(summary_frames, ignore_index=True)
                 if summary_frames
                 else pd.DataFrame(columns=["deployment_id", "window_start", "window_end"]))

    return windows.merge(summaries,on=["deployment_id", "window_start", "window_end"],how="left",)