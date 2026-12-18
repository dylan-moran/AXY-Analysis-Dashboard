from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objs as go
import numpy as np

from src.tides import get_tides, summarize_sharkwindows_by_tides
from src.app_helpers import deployment_sidebar, initialize, selected_deployment,load_selected_parquet
from src.config import CACHE_DIR, PROJECT_DIR, METADATA_FILE, DATA_DIR
from src.io import list_deployment_files
from src.plotting import plot_tides
from src.solar import add_night_shading

# START OF PAGE
st.set_page_config(page_title="Viewer", layout="wide")
initialize()
deployment_sidebar()

selected=selected_deployment()
if st.button(f"load {selected.stem}"):
    df=load_selected_parquet(selected,which_parquet="metrics")
    st.session_state.df=df
    st.dataframe(df.head(50))
    @st.fragment
    def display_deployment_period():
        df=st.session_state.df
        with st.form(key="deployment_period_display_clip"):
            col1,col2,col3,col4=st.columns([5,2,2,2])
            with col1: st.text("Browse deployment to find start and end points.")
            with col2: deployment_start=st.number_input("Start",1,len(df),1,1)
            with col3: deployment_end=st.number_input("Stop",2,len(df),len(df),1);st.caption(f"Max: {len(df)}")
            st.form_submit_button("Refresh Plots")

        clip=df.iloc[deployment_start-1:deployment_end]
        max_points=50000
        step=max(1,int(np.ceil(len(clip)/max_points)))
        accel=clip.iloc[::step][["Timestamp","index_val","accX","accY","accZ"]]
        mag_idx=np.flatnonzero(clip["magX"].notna().to_numpy())
        mag_step=max(1,int(np.ceil(len(mag_idx)/max_points)))
        mag=clip.iloc[mag_idx[::mag_step]][["Timestamp","index_val","magX","magY","magZ","Depth","Temp","roll","pitch","heading_mag"]]


        fig=make_subplots(rows=6,cols=1,shared_xaxes=False,vertical_spacing=.04,subplot_titles=["Acceleration","Magnetometer","Depth","Temperature"])
        fig.add_trace(go.Scatter(x=accel['index_val'],y=accel["accX"],name="accX",line=dict(color="blue"),mode="lines"),row=1,col=1)
        fig.add_trace(go.Scatter(x=accel['index_val'],y=accel["accY"],name="accY",line=dict(color="red"),mode="lines"),row=1,col=1)
        fig.add_trace(go.Scatter(x=accel['index_val'],y=accel["accZ"],name="accZ",line=dict(color="green"),mode="lines"),row=1,col=1)
        if not mag.empty:
            fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["magX"],name="magX",line=dict(color="blue"),mode="lines"),row=2,col=1)
            fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["magY"],name="magY",line=dict(color="red"),mode="lines"),row=2,col=1)
            fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["magZ"],name="magZ",line=dict(color="green"),mode="lines"),row=2,col=1)
            fig.add_trace(go.Scatter(x=mag['Timestamp'],y=mag["Depth"],name="Depth",mode="lines"),row=3,col=1)
            fig.add_trace(go.Scatter(x=mag['Timestamp'],y=mag["Temp"],name="Temperature",mode="lines"),row=4,col=1)
            #fig.add_trace(go.Scatter(x=mag['Timestamp'],y=mag["roll"],name="Roll",mode="lines"),row=5,col=1)
            fig.add_trace(go.Scatter(x=mag['Timestamp'],y=mag["pitch"],name="Pitch",mode="lines"),row=5,col=1)
            fig.add_trace(go.Scatter(x=mag['Timestamp'],y=mag["heading_mag"],name="Heading",mode="lines"),row=6,col=1)
        fig.update_layout(height=850,hovermode="x unified",margin=dict(t=60,l=50,r=20,b=30))
        fig.update_yaxes(autorange="reversed",row=3,col=1)
        #if not clip.empty: add_night_shading(fig,clip["Timestamp"].min(),clip["Timestamp"].max(),rows=4)
        st.plotly_chart(fig)


    display_deployment_period()