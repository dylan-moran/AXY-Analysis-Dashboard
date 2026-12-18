from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objs as go
import numpy as np
from pyproj import Transformer

from src.app_helpers import deployment_sidebar, initialize, load_selected_parquet, selected_deployment
from src.config import CACHE_DIR, DATA_DIR, PROJECT_DIR
from src.io import list_deployment_files
from src.dead_reckoning import constant_speed_track, plot_constant_speed_track, plot_relative_path

# INITIALIZE GLOBAL VARS
if "dr_built" not in st.session_state: st.session_state.dr_built=False


st.set_page_config(page_title="Dead Reckoning", layout="wide")
initialize()
deployment_sidebar()
st.title("Dead Reckoning")



selected = selected_deployment()
if selected is None:st.stop()

if("LS") in selected.stem:
    spp="Leopard Shark"
    k_const=0.55
    st.info(f"Species is {spp} with k-constant {k_const}.")


if st.button(f"Calculate Constant speed track: {selected_deployment().stem}"):
    d=load_selected_parquet(selected,which_parquet="metrics")
    d=d[d["heading_tilt"].notna()].reset_index()
    deadreckoning_fs= 1/ (d['t'].iloc[1]-d['t'].iloc[0])
    with st.expander("View Deadreckoning Input data"):
        st.caption(f"Filtered to {deadreckoning_fs}Hz (only valid magnetometer data)")
        st.dataframe(d)

    try:
        d["dt_s"] = 1.0
        d.loc[0, "dt_s"] = 0

        st.plotly_chart(px.line(x=d["Timestamp"], y=d["heading_tilt"], title="Heading (deg)"))

        # UNWRAP HEADING
        d["dx"] = np.sin(d["heading_tilt"]) * d["dt_s"]
        d["dy"] = np.cos(d["heading_tilt"]) * d["dt_s"]
        st.plotly_chart(px.line(x=d["Timestamp"], y=d["dy"], title="dy (m)"))
        d["relative_x"] = d["dx"].cumsum()
        d["relative_y"] = d["dy"].cumsum()

        fig=px.line(
            d,
            x="relative_x",
            y="relative_y",
            title="Constant-Speed Relative Dead-Reckoned Track"
        )
        st.plotly_chart(fig)
        st.session_state["d"]=d
        st.session_state["dr_built_for"]=selected.stem


    except ValueError as e:
        st.error(str(e))
        st.stop()


if st.session_state.get("dr_built_for")==selected.stem:
    if st.button("Overlay on map"):
        d=st.session_state.d

        start_lat=36.8196
        start_lon=-121.737

        bearing_deg=220
        scale_m_per_unit=2.5

        to_xy=Transformer.from_crs("EPSG:4326","EPSG:32610",always_xy=True)
        to_ll=Transformer.from_crs("EPSG:32610","EPSG:4326",always_xy=True)

        x0,y0=to_xy.transform(start_lon,start_lat)
        b=np.deg2rad(bearing_deg)

        d["east_m"]=scale_m_per_unit*(d["relative_x"]*np.cos(b)+d["relative_y"]*np.sin(b))
        d["north_m"]=scale_m_per_unit*(-d["relative_x"]*np.sin(b)+d["relative_y"]*np.cos(b))

        d["utm_x"]=x0+d["east_m"]
        d["utm_y"]=y0+d["north_m"]

        d["lon"],d["lat"]=zip(*[
            to_ll.transform(x,y)
            for x,y in zip(d["utm_x"],d["utm_y"])
        ])


        fig=px.scatter_map(
            d,
            lat="lat",
            lon="lon",
            color="Depth",
            color_continuous_scale="Viridis",
            zoom=13,
            map_style="satellite",
            title="Relative Track Colored by Depth"
        )

        fig.update_traces(marker={"size":4})

        fig.add_scattermap(
            lat=[start_lat],
            lon=[start_lon],
            mode="markers",
            marker={"size":12,"color":"green"},
            name="Start"
        )

        fig.add_scattermap(
            lat=[d["lat"].iloc[-1]],
            lon=[d["lon"].iloc[-1]],
            mode="markers",
            marker={"size":12,"color":"red"},
            name="End"
        )

        fig.update_layout(height=750)
        st.plotly_chart(fig)