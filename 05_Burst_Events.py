from __future__ import annotations

from datetime import timedelta

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.app_helpers import deployment_sidebar, initialize, selected_deployment, load_selected_parquet
from src.events import detect_tailbeat_peaks, tailbeat_frequency, detect_bursts
from src.plotting import event_window, burst_deployment_timeline
from src.config import CACHE_DIR

# GLOBAL VARS
if "df_loaded_for_bursts" not in st.session_state: st.session_state.df_loaded_for_bursts = False


#### START OF PAGE
st.set_page_config(page_title="Bursts and tailbeats", layout="wide")
initialize()
deployment_sidebar()

st.title("Burst events and tailbeats")
selected = selected_deployment()
if selected is None:
    st.stop()

if st.button(f"Load {selected.stem}"):
    data=load_selected_parquet(selected,which_parquet="metrics")
    st.session_state["data"]=data
    st.caption(f"{selected.stem}: loaded from cache.")
    st.session_state["df_loaded_for_bursts"]=True


if st.session_state.get("df_loaded_for_bursts",False):
    with st.form(key="burst_settings_form", clear_on_submit=False):
        settings={}
        col1,col2,col3 = st.columns(3)
        with col1:
            settings["burst_method"] = st.selectbox("Burst method", ["Upper quantile", "large depth change","Baseline factor", "Fixed VeDBA threshold"], index=0)
            settings["burst_quantile"] = st.number_input("Burst upper quantile", 0.90, 0.9999, value=0.999, step=0.001, format="%.4f")
            settings["depth_change_threshold"]=st.number_input("5s depth change threshold",1.0,50.0,value=3.0,step=0.5,format="%.1f")
        with col2:       
            settings["min_burst_duration_s"] = st.number_input("Minimum burst duration (s)", 0.0, 3600.0, 5.0, 0.5)
            settings["merge_gap_s"] = st.number_input("Merge burst gap (s)", 0.0, 3600.0, 5.0, 1.0)
        with col3:
            settings["tailbeat_axis"] = st.selectbox("Tailbeat axis", ["accX_dyn", "accY_dyn", "accZ_dyn"], index=1)
            settings["lowpass_cutoff_hz"] = st.number_input("Low-pass cutoff (Hz)", 0.01, 5.0, 0.20, 0.01)

        if st.form_submit_button("Detect bursts"):
            data=st.session_state["data"]
            st.info("Detecting bursts")
            bursts, threshold = detect_bursts(data, 
                                                method=str(settings["burst_method"]), 
                                                quantile=float(settings["burst_quantile"]), 
                                                min_duration_s=float(settings["min_burst_duration_s"]), 
                                                merge_gap_s=float(settings["merge_gap_s"]),
                                                depth_change_threshold=float(settings['depth_change_threshold']))
            bursts.attrs["threshold"] = threshold
            st.info(f"{len(bursts)} bursts detected")
            st.session_state["bursts"] = bursts
            st.session_state["burst_deployment_timeline"]=burst_deployment_timeline(data,bursts)

    #if st.session_state.get("burst_deployment_timeline",False):
    #    st.plotly_chart(st.session_state["burst_deployment_timeline"])
            



    selected_event = None
    if "bursts" in st.session_state:
        data=st.session_state["data"]
        bursts=st.session_state["bursts"]
        col1,col2,col3 = st.columns(3)
        with col1:
            burst_id = st.number_input("Burst event to inspect", min_value=1, max_value=len(bursts), value=1, step=1)
        with col2:
            before = st.number_input("Seconds before event", 1.0, 300.0, 90.0, 1.0)
        with col3:
            after = st.number_input("Seconds after event", 1.0, 3600.0, 90.0, 1.0)
            st.caption("max = 3600s (1hr)")
        selected_event = bursts.loc[bursts["burst_id"] == burst_id].iloc[0]
        start = selected_event["start_time"] - timedelta(seconds=before)
        end = selected_event["end_time"] + timedelta(seconds=after)
        st.subheader(f"Burst {burst_id}: {selected_event['start_time'].strftime("%Y-%m-%d %H:%M:%S")} to {selected_event['end_time'].strftime("%H:%M:%S")}")
        st.plotly_chart(event_window(data, start, end), width='stretch')

        st.subheader("Burst event table")
        st.dataframe(bursts, width='stretch', hide_index=True)
        st.dataframe(data.columns, width='stretch', hide_index=True)


    if selected_event is not None:
        st.divider()
        st.subheader("Tailbeat analysis in selected burst")
        axes = ["accX_dyn", "accY_dyn", "accZ_dyn"]
        axis = st.selectbox("Tailbeat axis", axes, index=axes.index(settings["tailbeat_axis"]))
        tailbeat_data = data[(data["Timestamp"] >= start)& (data["Timestamp"] <= end)].copy()

        if len(tailbeat_data) < 5:
            st.warning("The selected burst contains too few samples for tailbeat analysis.")
        else:
            fs = round(1/(data['t'].iloc[1]-data['t'].iloc[0]))
            peaks, smooth, _ = detect_tailbeat_peaks(
                tailbeat_data[axis],
                fs,
                2.0, #             float(settings["tailbeat_smooth_sigma"])
                0.25 #             float(settings["tailbeat_min_period_s"]),
            )
            frequency = tailbeat_frequency(peaks, fs, tailbeat_data["Timestamp"])
            columns = st.columns(3)
            columns[0].metric("Candidate peaks", len(peaks))
            columns[1].metric("Median frequency (Hz)", f"{frequency['freq_hz'].median():.3f}" if not frequency.empty else "NA")
            columns[2].metric("Median period (s)", f"{frequency['period_s'].median():.3f}" if not frequency.empty else "NA")
            plot = pd.DataFrame({"Timestamp": tailbeat_data["Timestamp"].to_numpy(), axis: tailbeat_data[axis].to_numpy(), "smoothed": smooth})
            st.line_chart(plot.set_index("Timestamp"), height=350)
            st.dataframe(frequency, width='stretch', hide_index=True)
