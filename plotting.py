from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from .solar import add_night_shading


def _downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    return df.iloc[:: max(1, len(df) // max_points)].copy()


def deployment_overview(df: pd.DataFrame, max_points: int = 10000) -> go.Figure:
    """Plot high-rate activity and lower-rate environmental channels."""
    activity = _downsample(df, max_points)
    depth = df.loc[df["Depth"].notna(), ["Timestamp", "Depth"]]
    temperature = df.loc[df["Temp"].notna(), ["Timestamp", "Temp"]]
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=["VeDBA / ODBA", "Jerk", "Depth", "Temperature"],
    )
    fig.add_trace(go.Scatter(x=activity["Timestamp"], y=activity["VeDBA"], name="VeDBA", mode="lines"), row=1, col=1)
    fig.add_trace(go.Scatter(x=activity["Timestamp"], y=activity["ODBA"], name="ODBA", mode="lines"), row=1, col=1)
    fig.add_trace(go.Scatter(x=activity["Timestamp"], y=activity["jerk"], name="Jerk", mode="lines"), row=2, col=1)
    if not depth.empty:
        fig.add_trace(go.Scatter(x=depth["Timestamp"], y=depth["Depth"], name="Depth", mode="lines"), row=3, col=1)
    if not temperature.empty:
        fig.add_trace(go.Scatter(x=temperature["Timestamp"], y=temperature["Temp"], name="Temperature", mode="lines"), row=4, col=1)
    fig.update_layout(height=850, hovermode="x unified", margin=dict(t=60, l=50, r=20, b=30))
    fig.update_yaxes(autorange="reversed", row=3, col=1)
    if not activity.empty:
        add_night_shading(fig, activity["Timestamp"].min(), activity["Timestamp"].max(), rows=4)
    return fig




def deployment_histograms(df: pd.DataFrame) -> go.Figure:
    """Plot deployment depth, temperature, and ODBA distributions."""
    threshold = np.nanpercentile(df["ODBA"], 98)

    fig = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=["Depth", "Temperature", "ODBA (excluding top 2%)"],
    )
    fig.add_trace(go.Histogram(y=df["Depth"].dropna(), name="Depth", marker_color="blue"), row=1, col=1)
    fig.add_trace(go.Histogram(y=df["Temp"].dropna(), name="Temperature", marker_color="orange"), row=1, col=2)
    fig.add_trace(go.Histogram(y=df["ODBA"].where(df["ODBA"]<threshold), name="ODBA", marker_color="green"), row=1, col=3)
    fig.add_trace(go.Histogram(x=df["magX"], name="MagX", marker_color="red"), row=1, col=4)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    return fig


def event_window(df: pd.DataFrame, start_time, end_time) -> go.Figure:
    """Plot raw acceleration, activity, movement, depth, and temperature."""
    data = df[(df["Timestamp"] >= start_time) & (df["Timestamp"] <= end_time)]
    depth = data.loc[data["Depth"].notna(), ["Timestamp", "Depth"]]
    temperature = data.loc[data["Temp"].notna(), ["Timestamp", "Temp"]]
    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=["Raw acceleration", "VeDBA / ODBA", "Turn Rate", "Depth", "Temperature"],
    )
    for axis in ["accX", "accY", "accZ"]:
        fig.add_trace(go.Scatter(x=data["Timestamp"], y=data[axis], name=axis, mode="lines"), row=1, col=1)
    for metric in ["VeDBA", "ODBA"]:
        fig.add_trace(go.Scatter(x=data["Timestamp"], y=data[metric], name=metric, mode="lines"), row=2, col=1)
    #fig.add_trace(go.Scatter(x=data["Timestamp"], y=data["turn_rate_deg_s"], name="Turn rate", mode="lines"), row=3, col=1)
    if not depth.empty:
        fig.add_trace(go.Scatter(x=depth["Timestamp"], y=depth["Depth"], name="Depth", mode="lines"), row=4, col=1)
    if not temperature.empty:
        fig.add_trace(go.Scatter(x=temperature["Timestamp"], y=temperature["Temp"], name="Temperature", mode="lines"), row=5, col=1)
    fig.update_layout(height=500, hovermode="x unified")
    fig.update_yaxes(autorange="reversed", row=4, col=1)
    if not data.empty:
        add_night_shading(fig, data["Timestamp"].min(), data["Timestamp"].max(), rows=5)
    return fig


def activity_timeline(windows: pd.DataFrame, thresholds: dict, candidate_col: str = "low_tailbeat") -> go.Figure:
    """Plot fixed-window activity, tailbeat, depth, and temperature summaries."""
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=["Window median ODBA", "Median tailbeat frequency", "Mean depth", "Mean temperature"],
    )
    fig.add_trace(go.Scatter(x=windows["center_time"], y=windows["odba_median"], name="ODBA median", mode="lines+markers"), row=1, col=1)
    fig.add_hline(y=thresholds["low_odba"], line_dash="dash", line_color="green", annotation_text="low threshold", row=1, col=1)
    fig.add_trace(go.Scatter(x=windows["center_time"], y=windows["tb_freq_median"], name="Tailbeat frequency median", mode="lines+markers"), row=2, col=1)
    fig.add_trace(go.Scatter(x=windows["center_time"], y=windows["depth_mean"], name="Depth", mode="lines+markers"), row=3, col=1)
    fig.add_trace(go.Scatter(x=windows["center_time"], y=windows["temp_mean"], name="Temperature", mode="lines+markers"), row=4, col=1)
    if candidate_col in windows:
        for _, row in windows[windows[candidate_col]].iterrows():
            fig.add_vrect(x0=row["start_time"], x1=row["end_time"], fillcolor="orange", opacity=0.25, line_width=0, row="all")
    fig.update_layout(height=850, hovermode="x unified")
    fig.update_yaxes(autorange="reversed", row=3, col=1)
    if not windows.empty:
        add_night_shading(fig, windows["start_time"].min(), windows["end_time"].max(), rows=4)
    return fig


def activity_environment(windows: pd.DataFrame, color: str = "odba_mean") -> go.Figure:
    """Plot activity against experienced temperature and depth."""
    data = windows.dropna(subset=["temp_mean", "depth_mean"]).copy()
    if data.empty:
        return go.Figure().update_layout(title="No paired depth and temperature windows")
    fig = px.scatter(
        data,
        x="temp_mean",
        y="depth_mean",
        color=color,
        hover_data=["center_time", "odba_mean", "state", "low_stable", "low_tailbeat"],
        title="Activity by experienced temperature and depth",
    )
    fig.update_yaxes(autorange="reversed", title="Mean depth (m)")
    fig.update_xaxes(title="Mean temperature")
    return fig


def activity_state_boxplot(windows: pd.DataFrame, metric: str = "odba_median") -> go.Figure:
    """Plot the selected activity metric by activity state."""
    return px.box(windows, x="state", y=metric, points="outliers", color="state", title=f"{metric} by activity state")


def plot_tides(tides: pd.DataFrame) -> None:
    """Plot tidal water level across deployments."""
    
    fig = px.line(tides,x="value_index",y="water_level",color="deployment_id",
              labels={"value_index": "Time since deployment start (minutes)",
                      "water_level": "Tidal height (m)",
                      "deployment_id": "Shark ID",},
              title="Tidal height across deployments")
    
    return(fig)



def orientation_preview_figure(df,sample_hz=25):
    acc=[f"acc{a}" for a in "XYZ"];
    mag=[f"mag{a}" for a in "XYZ"];
    window=max(2,int(round(sample_hz*2)));
    raw=plot_sample(df[[c for c in ["Timestamp"]+acc if c in df.columns]].copy());
    smooth=plot_sample(df[acc].rolling(window,center=True,min_periods=max(1,window//2)).mean());
    has_mag=all(c in df.columns for c in mag);
    mag_df=plot_sample(df.loc[df[mag].notna().all(axis=1),[c for c in ["Timestamp"]+mag if c in df.columns]].copy()) if has_mag else None;fig=make_subplots(rows=3 if has_mag else 2,cols=1,shared_xaxes=False,subplot_titles=["Raw acceleration","2-second rolling acceleration"]+(["Raw magnetometer"] if has_mag else []))
    for row,data,cols in [(1,raw,acc),(2,smooth,acc)]+([(3,mag_df,mag)] if has_mag else []):
        x=data["Timestamp"] if "Timestamp" in data.columns else data.index
        for a,color in zip("XYZ",["blue","red","green"]):
            fig.add_trace(go.Scattergl(x=x,
                                       y=data[f"{cols[0][:3]}{a}" if row!=2 else f"acc{a}"],
                                       mode="lines",
                                       name=f"{'acc' if row<3 else 'mag'}{a}",
                                       line=dict(color=color)),row=row,col=1)
    fig.update_layout(height=800,margin=dict(t=60,l=50,r=20,b=30),hovermode="x unified")
    return fig

def plot_sample(df,max_points=50000):
    if len(df)<=max_points:return df
    return df.iloc[np.unique(np.linspace(0,len(df)-1,max_points,dtype=int))]
def rotation_qc_figure(before,after,prefix):
    colors={"X":"blue","Y":"red","Z":"green"};fig=make_subplots(rows=2,cols=1,shared_xaxes=True,subplot_titles=[f"{prefix.upper()} before rotation",f"{prefix.upper()} after rotation"])
    for row,data,suffix in [(1,before,""),(2,after,"_rot")]:
        cols=[f"{prefix}{a}{suffix}" for a in "XYZ"];d=data.dropna(subset=cols,how="any") if prefix=="mag" else data;x=d["Timestamp"] if "Timestamp" in d.columns else d.index
        for a in "XYZ":
            col=f"{prefix}{a}{suffix}"
            if col in d.columns:fig.add_trace(go.Scattergl(x=x,y=d[col],mode="lines",name=f"{prefix}{a}",line=dict(color=colors[a])),row=row,col=1)
    fig.update_layout(height=700,margin=dict(t=60,l=50,r=20,b=30),hovermode="x unified")
    return fig
def rotation_qc_figures(before,after):
    return {"acceleration":rotation_qc_figure(before,after,"acc"),"magnetometer":rotation_qc_figure(before,after,"mag")}
def save_rotation_qc_images(figures,out_dir):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    for name,fig in figures.items():fig.write_image(out_dir/f"{name}_before_after.png",width=1600,height=900)






def burst_ids_for_hover(data,bursts):
    "used inside burst_deployment_timeline()"
    ids=np.full(len(data),"",dtype=object)
    for event in bursts.itertuples(index=False):
        ids[data["Timestamp"].between(event.start_time,event.end_time)]=str(event.burst_id)
    return ids

def burst_deployment_timeline(df,bursts,max_points=50000):
    step=max(1,int(np.ceil(len(df)/max_points)))
    acc=df.iloc[::step][["Timestamp","accX","accY","accZ"]]
    depth=df.loc[df["Depth"].notna(),["Timestamp","Depth","5s_depth_change"]]
    temp=df.loc[df["Temp"].notna(),["Timestamp","Temp"]]
    depth=depth.iloc[::max(1,int(np.ceil(len(depth)/max_points)))]
    temp=temp.iloc[::max(1,int(np.ceil(len(temp)/max_points)))]
    fig=make_subplots(rows=4,cols=1,shared_xaxes=False,subplot_titles=["Acceleration","Depth","Temperature"],vertical_spacing=0.05)
    for col,color in [("accX","blue"),("accY","red"),("accZ","green")]:
        fig.add_trace(go.Scattergl(x=acc["Timestamp"],y=acc[col],name=col,mode="lines",line=dict(color=color)),row=1,col=1)
    fig.add_trace(go.Scattergl(x=depth["Timestamp"],y=depth["Depth"],name="Depth",mode="lines"),row=2,col=1)
    fig.add_trace(go.Scatter(x=depth["Timestamp"],y=depth["5s_depth_change"],name="Depth Change (5s)",mode="lines",line=dict(color="black"),opacity=0.5),row=3,col=1)
    fig.add_trace(go.Scattergl(x=temp["Timestamp"],y=temp["Temp"],name="Temperature",mode="lines"),row=4,col=1)
    for event in bursts.itertuples(index=True):
        fig.add_vline(x=event.start_time,y0=0,y1=1,opacity=0.1,row="all",col=1)
    fig.update_yaxes(autorange="reversed",row=2,col=1)
    fig.update_layout(height=500,hovermode="x unified",margin=dict(t=60,l=50,r=20,b=35))
    if not acc.empty:
        add_night_shading(fig, acc["Timestamp"].min(), acc["Timestamp"].max(), rows=3)
    return fig