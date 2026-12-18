from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta

import pandas as pd
import plotly.graph_objects as go

from .config import DISPLAY_TIMEZONE


MONTEREY_LAT = 36.60
MONTEREY_LON = -121.89


def _solar_event(local_day: date, zenith: float, event: str) -> pd.Timestamp | None:
    n = local_day.timetuple().tm_yday
    lng_hour = MONTEREY_LON / 15.0
    t = n + ((6 - lng_hour) / 24.0 if event == "rise" else (18 - lng_hour) / 24.0)
    mean_anom = 0.9856 * t - 3.289
    true_long = (mean_anom + 1.916 * math.sin(math.radians(mean_anom)) + 0.020 * math.sin(math.radians(2 * mean_anom)) + 282.634) % 360
    right_asc = math.degrees(math.atan(0.91764 * math.tan(math.radians(true_long)))) % 360
    right_asc = (right_asc + (math.floor(true_long / 90) * 90 - math.floor(right_asc / 90) * 90)) / 15.0
    sin_dec = 0.39782 * math.sin(math.radians(true_long))
    cos_dec = math.cos(math.asin(sin_dec))
    cos_h = (math.cos(math.radians(zenith)) - sin_dec * math.sin(math.radians(MONTEREY_LAT))) / (cos_dec * math.cos(math.radians(MONTEREY_LAT)))
    if cos_h > 1 or cos_h < -1:
        return None
    h = (360 - math.degrees(math.acos(cos_h)) if event == "rise" else math.degrees(math.acos(cos_h))) / 15.0
    utc_hour = (h + right_asc - 0.06571 * t - 6.622 - lng_hour) % 24
    hour = int(utc_hour)
    minute_float = (utc_hour - hour) * 60
    minute = int(minute_float)
    second = int(round((minute_float - minute) * 60))
    if second == 60:
        second, minute = 0, minute + 1
    if minute == 60:
        minute, hour = 0, (hour + 1) % 24
    return pd.Timestamp(datetime.combine(local_day, time(hour, minute, second)), tz="UTC").tz_convert(DISPLAY_TIMEZONE)


def night_intervals(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start = pd.Timestamp(start_ts).tz_convert(DISPLAY_TIMEZONE)
    end = pd.Timestamp(end_ts).tz_convert(DISPLAY_TIMEZONE)
    days = pd.date_range(start.date() - timedelta(days=1), end.date() + timedelta(days=1), freq="D")
    rows = []
    for day in days:
        rows.append((day.date(), _solar_event(day.date(), 96.0, "set"), _solar_event(day.date() + timedelta(days=1), 96.0, "rise")))
    intervals = []
    for _, dusk, dawn in rows:
        if dusk is None or dawn is None:
            continue
        x0, x1 = max(dusk, start), min(dawn, end)
        if x0 < x1:
            intervals.append((x0, x1))
    return intervals


def add_night_shading(fig: go.Figure, start_ts: pd.Timestamp, end_ts: pd.Timestamp, rows: int = 1) -> go.Figure:
    for x0, x1 in night_intervals(start_ts, end_ts):
        for row in range(1, rows + 1):
            fig.add_vrect(x0=x0, x1=x1, fillcolor="grey", opacity=0.16, line_width=0, row=row, col=1)
    return fig

