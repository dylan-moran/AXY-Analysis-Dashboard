from pathlib import Path

import plotly.express as px
import numpy as np
import pandas as pd
import requests as req
import streamlit as st
import plotly.graph_objects as go

def constant_speed_track(
        df: pd.DataFrame,
        speed: float = 1, # in m/s
        ) -> pd.DataFrame:
    """ Constant speed track estimation from depth and time data.
    Assumes a constant speed and uses depth changes to estimate vertical movement. 
    Horizontal movement is estimated based on the time elapsed and the constant speed."""

    df = df.copy().dropna(subset="magX")
    df["relative_speed"]=1.0
    
    df["dt_s"] = (df["Timestamp"].diff().dt.total_seconds())
    
    df["heading_rad"]=np.arctan2(df["magX"], df["magY"])

    df["heading_rad"] = np.arctan2(df["magX"], df["magY"])
    initial_heading = df["heading_rad"].iloc[0]

    df["relative_heading_rad"] = np.arctan2(
        np.sin(df["heading_rad"] - initial_heading),
        np.cos(df["heading_rad"] - initial_heading))

    df["relative_heading_deg"] = (np.rad2deg(df["relative_heading_rad"]) % 360)

    # Calculate Displacement
    df["dx"] = (df["relative_speed"] * np.sin(df["relative_heading_rad"]) *df["t"])

    df["dy"] = (df["relative_speed"] * np.cos(df["relative_heading_rad"]) *df["t"])

    df["relative_x"] = df["dx"].cumsum()
    df["relative_y"] = df["dy"].cumsum()

    df["step_length"] = np.sqrt(df["dx"] ** 2 + df["dy"] ** 2)

    df["relative_path_length"] = (df["step_length"].cumsum())
    
    return df

def plot_constant_speed_track(df: pd.DataFrame) -> None:
    """Plot the constant speed track."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["relative_x"], y=df["relative_y"], mode="lines", name="Track"))
    fig.update_layout(title="Constant Speed Track", xaxis_title="Relative X (m)", yaxis_title="Relative Y (m)", height=600, width=800)

    return fig


def plot_relative_path(df:pd.DataFrame)->None:
    fig = px.line(
        df,
        x="relative_x",
        y="relative_y",
        title="Constant-Speed Relative Dead-Reckoned Track",
        labels={
            "relative_x": "Relative X",
            "relative_y": "Relative Y"})
    fig.add_scatter(
        x=[df["relative_x"].iloc[0]],
        y=[df["relative_y"].iloc[0]],
        mode="markers",
        marker=dict(color="green", size=10),
        name="Start")
    fig.add_scatter(
        x=[df["relative_x"].iloc[-1]],
        y=[df["relative_y"].iloc[-1]],
        mode="markers",
        marker=dict(color="red", size=10),
        name="End")
    fig.update_yaxes(scaleanchor="x",scaleratio=1)


    return fig