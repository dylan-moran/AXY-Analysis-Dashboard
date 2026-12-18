from io import BytesIO
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from src.app_helpers import deployment_sidebar,initialize,selected_deployment,load_selected_parquet
from src.config import CACHE_DIR
from src.summaries import summarize_activity_windows
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.solar import add_night_shading

def plot_window_metrics(windows,max_points=50000):
    d=windows.copy()
    if len(d)>max_points:d=d.iloc[::int(np.ceil(len(d)/max_points))]
    d["center_time"]=d["start_time"]+(d["end_time"]-d["start_time"])/2
    window_len=round((d["end_time"].iloc[0]-d["start_time"].iloc[0]).total_seconds())

    fig=make_subplots(rows=5,cols=1,
                      vertical_spacing=0.1,
                      shared_xaxes=False,
                      subplot_titles=["Tailbeat Frequency","VeDBA", "Median Change in Heading per s","Depth","Temperature"])
    fig.add_trace(go.Scatter(x=d["center_time"],y=d['tb_freq_hz'],name="Tailbeat Frequency (Hz)",mode="lines"),row=1,col=1)
    fig.add_trace(go.Scatter(x=d["center_time"],y=d['VeDBA_median'],name="VeDBA",mode="lines"),row=2,col=1)
    fig.add_trace(go.Scatter(x=d["center_time"],y=d["turning_angle_change_median"],name="Median Heading Change per s"),row=3,col=1)
    fig.add_trace(go.Scatter(x=d["center_time"],y=d['Depth_median'],name="Depth",mode="lines"),row=4,col=1)   
    fig.add_trace(go.Scatter(x=d["center_time"],y=d['Temp_median'],name="Temperature",mode="lines"),row=5,col=1)
    fig.update_yaxes(autorange="reversed", row=4, col=1)
    fig.update_layout(title=f"Summarized Activities: {window_len}s",
                      hovermode="x unified",
                      margin=dict(t=60,l=55,r=20,b=35))
    if not d.empty:
        add_night_shading(fig, d["start_time"].min(), d["end_time"].max(), rows=5)
    return fig


############### START CODE

st.set_page_config(page_title="Window summaries",layout="wide")
initialize()
deployment_sidebar()

st.title("Deployment window summaries")
selected=selected_deployment()
if selected is None:st.stop()
metrics_path=Path(CACHE_DIR)/f"{selected.stem}.metrics.parquet"
if not metrics_path.exists():st.error(f"Metrics file not found: {metrics_path}. Process the {selected.stem} with Page 2!");st.stop()

window_sec=st.number_input("Window length (seconds)",1,3600,60)
st.caption("Min: 1s    Max: 3600s (1hr)")
if window_sec <5:
    st.info("Warning- Tailbeat frequency is unreliable for windows under 5 seconds")

if st.button("Calculate summaries",type="primary"):
    df=load_selected_parquet(selected,which_parquet="metrics")
    fs=round(1/(df['t'].iloc[1]-df['t'].iloc[0]))
    summary=summarize_activity_windows(df,window_sec=window_sec,fs=fs)
    summary["deployment_id"]=selected.stem
    st.plotly_chart(plot_window_metrics(summary),height=800)
    with st.expander("Show summarized data"):
        st.dataframe(summary)
    summary.to_parquet(path=f"{CACHE_DIR}/{selected.stem}.{window_sec}sec_summary.parquet",
                       index=False)
    
    st.session_state["window_summary_name"]=f"{selected.stem}.{window_sec}sec_summary.parquet"

    st.success(f"{window_sec}sec summary file for {selected.stem} is autosaved to Cache DIR")

