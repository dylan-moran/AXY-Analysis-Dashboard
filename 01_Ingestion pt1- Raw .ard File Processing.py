from __future__ import annotations
import pandas as pd
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.app_helpers import deployment_sidebar, initialize, selected_deployment
from src.config import CACHE_DIR, DATA_DIR, DISPLAY_TIMEZONE,METADATA_FILE, METADATA_COLUMNS
from src.io import list_deployment_files, read_flexible_csv, read_and_standardize_deployment,rename_columns,parse_timestamp,coerce_numeric,read_selected_metadata,load_metadata_file
from src.plotting import deployment_histograms, deployment_overview
from src.solar import add_night_shading




# Session states for making the panels appear in correct order and timing
if "RAW_DATA_LOADED" not in st.session_state: st.session_state.RAW_DATA_LOADED=False
if "DF_PREPARED" not in st.session_state: st.session_state.DF_PREPARED=False
if "calibration_period_confirmed" not in st.session_state: st.session_state.calibration_period_confirmed=False
if "mag_offsets_applied" not in st.session_state: st.session_state.mag_offsets_applied=False
if "deployment_period_confirmed" not in st.session_state: st.session_state.deployment_period_confirmed=False 
if "start_time_confirmed" not in st.session_state: st.session_state.start_time_confirmed=False
###############################33
# Page Start

st.set_page_config(page_title="Raw Deployment Processing", layout="wide")
initialize()
deployment_sidebar()

st.title("Raw Deployment ingestion")
st.text("This page will ingest raw CSVs directly from .ard conversion.")
files = list_deployment_files(DATA_DIR)
st.write(f"Found **{len(files)}** deployment file(s) in `{DATA_DIR}`.")
selected = selected_deployment()
st.subheader(f"Selected deployment: {selected.stem if selected else 'None'}")
if selected is None:
    st.stop()

"""Load a raw deployment CSV file and return a DataFrame."""
st.header("Step 1: Load and prepare CSV")

if st.session_state.RAW_DATA_LOADED == False:
    st.caption("This will load the raw csv, parse clean and prepare columns for later")
    if st.button("Load CSV",type="primary"):
        with st.spinner(f"Loading {selected.stem}... \n This make take 5+ minutes for large deployments. its worth the wait"):
            try:
                df = pd.read_csv(selected, sep=None, engine='python')
            except Exception:
                # fallback options
                for sep in [',', '\t', ';']:
                    try:
                        df = pd.read_csv(selected, sep=sep,header=0)
                        break
                    except Exception:
                        continue

            st.success(f"Loaded {len(df)} rows from {selected.name}")
            st.text(f"File MB:{selected.stat().st_size/1e6}")
            st.text(f"Shape:{df.shape}")
            st.text(f"Dataframe MB:{df.memory_usage(deep=True).sum()/1e6}")
            df=df.iloc[250:-1000].reset_index(drop=True)
            st.caption("First and last 250 rows are trimmed to remove magnet swipes")

            with st.expander("Show raw data"):
                head_num = st.number_input("Number of rows to show", 1, 1000, 50)
                st.dataframe(df.head(head_num), width='stretch', hide_index=True)
            
            # FLEXIBLE RENAMING OF COLUMNS
            MAPPING={
                'Temp': ['Temp. (°C)', 'Temperature', 'TempC', 'Temp. (?C)'],
                'Depth': ['Press. (mBar)', 'Pressure','Press. (mBar)' 'Depth'],
                'accX': ['X', 'AccX','Acc_X'],
                'accY': ['Y', 'AccY', 'Acc_Y'],
                'accZ': ['Z', 'AccZ','Acc_Z'],
                'magX': ['magX', 'MagX', 'Mag_X'],
                'magY': ['magY', 'MagY', 'Mag_Y'],
                'magZ': ['magZ', 'MagZ', 'Mag_Z']}
            cols_lower = {c.lower(): c for c in df.columns}  # map lowercase → original
            rename_dict = {}
            for canonical, variants in MAPPING.items():
                for v in variants:
                    v_lower = v.lower()
                    if v_lower in cols_lower:
                        rename_dict[cols_lower[v_lower]] = canonical
                        break
            df=df.rename(columns=rename_dict)

            # FLEXIBLE DATE TIME COLUMN JOINING / PARSING
            date_col = None
            time_col = None
            # IF THERE IS A SINGLE DATETIME COLUMN
            for key in ['timestamp']:
                if key in cols_lower:
                    datetime_col = cols_lower[key]
                    break
                else:
                    datetime_col = None

            if datetime_col is not None:
                df['Timestamp'] = pd.to_datetime(df[datetime_col], errors='coerce')
            # IF DATE AND TIME ARE SEPERATE COLUMNS
            else:
                for key in cols_lower:
                    if 'date' in key:
                        date_col = cols_lower[key]
                    if key == 'time' or 'time' in key:
                        time_col = cols_lower[key]
                if date_col is not None and time_col is not None:
                    df['Timestamp'] = pd.to_datetime(df[date_col].astype(str) + ' ' + df[time_col].astype(str),errors='coerce', format="%Y/%d/%m %H:%M:%S.%f")
                else:
                    raise ValueError("Could not find datetime or Date+Time columns.")

            df["Timestamp"]=df["Timestamp"].dt.tz_localize('America/Los_Angeles')
            st.success("Date/Times parsed and coerced")
            df = coerce_numeric(df)
            required = ["accX", "accY", "accZ", "Timestamp"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                raise ValueError(f"Missing required columns: {', '.join(missing)}! ANCHOR cannot process your data" )


            # Get Sampling Frequency
            #  - first find time difference between two consecutive datapoints    
            diff =df["Timestamp"].iloc[1001]-df["Timestamp"].iloc[1000]
            if diff.total_seconds() <= 0:
                # If datetime column doesnt have decimals correctly,
                # count duplicate timestamps for sampling frequency
                dfsub=df.loc[0:100,'Timestamp']
                first_value = dfsub.iloc[0]
                # Count how many times it appears in that column
                count = (dfsub == first_value).sum() 
                # set count of duplicates as sampling frequency
                frequency = count
            else:
                frequency=1/pd.to_timedelta(diff).total_seconds()

            st.metric(label=f"Sampling Frequency",value=f"{frequency} Hz")

            if diff.total_seconds() == 0:
                st.warning(f"Heads up...no decimals in timestamps, adding decimals to timestamps")
                t0 = df['Timestamp'].iloc[0]  # first timestamp
                dt = 1 / frequency                # seconds per sample
                n = len(df)
                df['Timestamp'] = t0 + pd.to_timedelta(np.arange(n) * dt, unit='s')

            # Create standardized time column in seconds since start (gets OverWritten later when final df is ready)
            df['t'] = (df['Timestamp'] - df['Timestamp'].iloc[0]).dt.total_seconds()
            df['index_val']=np.arange(1,len(df)+1)
            st.session_state.tag_frequency=frequency
            df['deployment_id']=selected.stem

            # Check for Depth column
            if 'Depth' not in df.columns:
                st.warning(f"WARNING!!! Depth column not found.")
                depthcol=False
            else:
                st.success(f"Depth column found with {df['Depth'].notna().sum()} valid entries.")
                depthcol=True


            with st.expander("Show cleaned + standardized data"):
                head_num2 = st.number_input("Show Rows", 1, 1000, 50)
                st.dataframe(df.head(head_num2), width='stretch', hide_index=True)


            st.session_state.df=df
            st.session_state.RAW_DATA_LOADED=True
            st.session_state.DF_PREPARED = True


if st.session_state.DF_PREPARED is True:
    st.subheader("Step 1b. Select species")
    st.session_state.species=st.selectbox("Select the species",
                            ["carcharodon_carcharias",
                            "triakis_semifasciata",
                            "mylobatis_californica"],
                            index=1,
                            key="species_select")
    
    st.divider()

    df=st.session_state.df
    st.title("Step 2) Calibration")
    st.text("Browse deployment for calibration period")
    st.text("Once you've identified the start and stop row indicies (see below), press 'This is the calibration'. Proceed to the next step")
    st.header("Step 2a) Find the calibration period")
    st.subheader("Showing first 30,000 pts to find calibration")
    st.caption("When you are sure the clip points show the calibration period, press 'Confirm Calibration' below the plots")
    @st.fragment    # makes a container that can run/refresh independently of the rest of the app
    def display_calibration_period():
        with st.form(key="calibration_display_clip"):
            col1,col2,col3,col4=st.columns([2,2,2,5])
            with col1: st.text("Find calibration clip points")
            with col2: cal_start=st.number_input("Start ",min_value=1,max_value=len(df),value=1,step=1)
            with col3: cal_end=st.number_input("Stop ",min_value=2,max_value=len(df),value=30000,step=1)
            st.form_submit_button("Refresh Plots")
        # Clip points based on form above
        df_display=df.iloc[cal_start-1:cal_end].copy()
        df_display["index_val"]=np.arange(cal_start,cal_start+len(df_display))
        # These channels run at different Hz than accXYZ's
        mag=df_display.loc[df_display["magX"].notna(),["Timestamp","magX","magY","magZ"]]
        if 'Depth' in df.columns:
            depth=df_display.loc[df_display["Depth"].notna(),["Timestamp","Depth"]]
        else:
            depth=[]
        temperature=df_display.loc[df_display["Temp"].notna(),["Timestamp","Temp"]]
        fig=make_subplots(rows=4,cols=1,shared_xaxes=False,vertical_spacing=0.04,subplot_titles=["Acceleration","Magnetometer","Depth","Temperature"])
        fig.add_trace(go.Scatter(x=df_display["index_val"],y=df_display["accX"],name="accX",line=dict(color="blue"),mode="lines"),row=1,col=1)
        fig.add_trace(go.Scatter(x=df_display["index_val"],y=df_display["accY"],name="accY",line=dict(color="red"),mode="lines"),row=1,col=1)
        fig.add_trace(go.Scatter(x=df_display["index_val"],y=df_display["accZ"],name="accZ",line=dict(color="green"),mode="lines"),row=1,col=1)
        fig.add_trace(go.Scatter(x=mag["Timestamp"],y=mag["magX"],name="magX",line=dict(color="blue"),mode="lines"),row=2,col=1)
        fig.add_trace(go.Scatter(x=mag["Timestamp"],y=mag["magY"],name="magY",line=dict(color="red"),mode="lines"),row=2,col=1)
        fig.add_trace(go.Scatter(x=mag["Timestamp"],y=mag["magZ"],name="magZ",line=dict(color="green"),mode="lines"),row=2,col=1)
        if not depth.empty: fig.add_trace(go.Scatter(x=depth["Timestamp"],y=depth["Depth"],name="Depth",mode="lines"),row=3,col=1)
        if not temperature.empty: fig.add_trace(go.Scatter(x=temperature["Timestamp"],y=temperature["Temp"],name="Temperature",mode="lines"),row=4,col=1)
        fig.update_layout(height=850,hovermode="x unified",margin=dict(t=60,l=50,r=20,b=30))
        fig.update_yaxes(autorange="reversed",row=3,col=1)
        if not df_display.empty: add_night_shading(fig,df_display["Timestamp"].min(),df_display["Timestamp"].max(),rows=4)
        st.plotly_chart(fig)


        with st.form("confirm_calibration_period"):
            if st.form_submit_button("CONFIRM Calibration Period"):
                st.session_state.calibration_period_start = cal_start
                st.session_state.calibration_period_end = cal_end
                st.session_state.calibration_period_confirmed = True
                st.session_state.df_calib=df.iloc[st.session_state.calibration_period_start-1:st.session_state.calibration_period_end].copy()
                st.rerun()

    display_calibration_period()



    if st.session_state.calibration_period_confirmed:
        st.header("Step 2b :  Hard Iron Calibration")
        st.success(f"Calibration clip points are {st.session_state.calibration_period_start} : {st.session_state.calibration_period_end}")
        df_calib=st.session_state.df_calib
        #plot_calibration_pointclouds()
        x = df_calib['magX'].dropna()
        y = df_calib['magY'].dropna()
        z = df_calib['magZ'].dropna()
        uncalibrated_cloud=go.Figure()
        uncalibrated_cloud.add_trace(go.Scatter(x=x, y=y, marker=dict(color="red"),name="X~Y"))
        uncalibrated_cloud.add_trace(go.Scatter(x=z, y=y, marker=dict(color="blue"),name="X~Z"))
        uncalibrated_cloud.add_trace(go.Scatter(x=y, y=z, marker=dict(color="green"),name="Y~Z"))
        uncalibrated_cloud.update_layout(title="Uncalibrated Magnetometer Point Clouds",
                                         yaxis=dict(scaleanchor="x",scaleratio=1))
        st.plotly_chart(uncalibrated_cloud)
        st.info("Offests use median to reduce outlier skew")

        mag_offsets = df_calib[['magX', 'magY', 'magZ']].median()
        offset0,offset1,offset2,offset3 = st.columns([2,4,4,4])
        with offset0:st.subheader("Offsets")
        with offset1:st.metric("MagX offset: ", value=mag_offsets.iloc[0])
        with offset2:st.metric("MagY offset: ", value=mag_offsets.iloc[1])
        with offset3:st.metric("MagZ offset: ", value=mag_offsets.iloc[2])

        if st.button("Apply Magnetometer Offsets"):
            st.session_state.mag_offsets = mag_offsets
            df['magX'] -= mag_offsets['magX']
            df['magY'] -= mag_offsets['magY']
            df['magZ'] -= mag_offsets['magZ']
            st.session_state.mag_offsets_applied = True
            st.session_state.df=df
            st.rerun()

    if st.session_state.mag_offsets_applied:
        df=st.session_state.df
        calibrated_df=df.iloc[st.session_state.calibration_period_start-1:st.session_state.calibration_period_end]
        #plot_calibration_pointclouds()
        calibrated_x = calibrated_df['magX'].dropna()
        calibrated_y = calibrated_df['magY'].dropna()
        calibrated_z = calibrated_df['magZ'].dropna()
        calibrated_cloud=go.Figure()
        calibrated_cloud.add_trace(go.Scatter(x=calibrated_x, y=calibrated_y, marker=dict(color="red"),name="X~Y"))
        calibrated_cloud.add_trace(go.Scatter(x=calibrated_z, y=calibrated_y, marker=dict(color="blue"),name="X~Z"))
        calibrated_cloud.add_trace(go.Scatter(x=calibrated_y, y=calibrated_z, marker=dict(color="green"),name="Y~Z"))
        calibrated_cloud.update_layout(title="Calibrated Magnetometer Point Clouds",
                                        yaxis=dict(scaleanchor="x",scaleratio=1))
        st.plotly_chart(calibrated_cloud)

        st.title("Step 3: Find Deployment Start / End")
        st.subheader("Hint: look at the depth & temp values for when the tag goes into the water and pops off...")
        @st.fragment
        def display_deployment_period():
            df=st.session_state.df
            with st.form(key="deployment_period_display_clip"):
                col1,col2,col3,col4=st.columns([5,2,2,2])
                with col1: st.text("Browse deployment to find start and end points.")
                with col2: deployment_start=st.number_input("Start",1,len(df),1,1)
                with col3: deployment_end=st.number_input("Stop",2,len(df),len(df),1)
                st.form_submit_button("Refresh Plots")

            clip=df.iloc[deployment_start-1:deployment_end]
            max_points=50000
            step=max(1,int(np.ceil(len(clip)/max_points)))
            accel=clip.iloc[::step][["Timestamp","index_val","accX","accY","accZ"]]
            mag_idx=np.flatnonzero(clip["magX"].notna().to_numpy())
            mag_step=max(1,int(np.ceil(len(mag_idx)/max_points)))
            mag=clip.iloc[mag_idx[::mag_step]][["Timestamp","index_val","magX","magY","magZ","Depth","Temp"]]
 

            fig=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.04,subplot_titles=["Acceleration","Magnetometer","Depth","Temperature"])
            fig.add_trace(go.Scatter(x=accel['index_val'],y=accel["accX"],name="accX",line=dict(color="blue"),mode="lines"),row=1,col=1)
            fig.add_trace(go.Scatter(x=accel['index_val'],y=accel["accY"],name="accY",line=dict(color="red"),mode="lines"),row=1,col=1)
            fig.add_trace(go.Scatter(x=accel['index_val'],y=accel["accZ"],name="accZ",line=dict(color="green"),mode="lines"),row=1,col=1)
            if not mag.empty:
                fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["magX"],name="magX",line=dict(color="blue"),mode="lines"),row=2,col=1)
                fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["magY"],name="magY",line=dict(color="red"),mode="lines"),row=2,col=1)
                fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["magZ"],name="magZ",line=dict(color="green"),mode="lines"),row=2,col=1)
                fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["Depth"],name="Depth",mode="lines"),row=3,col=1)
                fig.add_trace(go.Scatter(x=mag['index_val'],y=mag["Temp"],name="Temperature",mode="lines"),row=4,col=1)
            fig.update_layout(height=850,hovermode="x unified",margin=dict(t=60,l=50,r=20,b=30))
            fig.update_yaxes(autorange="reversed",row=3,col=1)
            #if not clip.empty: add_night_shading(fig,clip["Timestamp"].min(),clip["Timestamp"].max(),rows=4)
            st.plotly_chart(fig)

            with st.form("confirm_deployment_period"):
                if st.form_submit_button("Confirm Deployment Start / End Clip"):
                    df=df.iloc[deployment_start-1:deployment_end]
                    st.session_state.df=df
                    st.success(f"Deployment sliced from {deployment_start} to {deployment_end}")
                    st.session_state.deployment_period_confirmed=True
                    st.rerun()
        display_deployment_period()




        if st.session_state.deployment_period_confirmed:
            df=st.session_state.df
            st.title("Step 4: Verify Deployment Start Date/Time")
            st.subheader(f"Is {df["Timestamp"].iloc[0]} the right start time?")

            with st.form("confirm_start_time"):
                col1,col2=st.columns(2)
                with col1:st.session_state.deployment_start_time=st.datetime_input(label="Set new deployment start time (tz=local) (leave as-is if correct)",format="MM/DD/YYYY",value=df["Timestamp"].iloc[0],step=60)
                with col2: 
                    if st.form_submit_button("Confirm / Set deployment start time"):
                        if st.session_state.deployment_start_time==df["Timestamp"].iloc[0]:
                            st.session_state.final_df=df
                            st.session_state.start_time_confirmed=True   
                        else:
                            n=len(df)
                            dt=1/st.session_state.tag_frequency
                            start_time=pd.to_datetime(st.session_state.deployment_start_time, format="%m/%d/%Y %H:%M:S.%f")
                            df["Timestamp"]= start_time+ pd.to_timedelta(np.arange(n) * dt, unit='s')
                            df['Date']=df['Timestamp'].dt.date
                            df['Time']=df['Timestamp'].dt.time          
                            df['t'] = (df['Timestamp'] - start_time).dt.total_seconds()
                            df['index_val']=np.arange(1,len(df)+1)
                            st.session_state.final_df=df
                            st.session_state.start_time_confirmed=True


        if st.session_state.start_time_confirmed==True:
            df=st.session_state.final_df
            if df["Timestamp"].dt.tz is None:
                df["Timestamp"]=df["Timestamp"].dt.tz_localize('America/Los_Angeles')
            st.success(f"Deployment start confirmed as {st.session_state.deployment_start_time}")
            st.divider()
            st.header("Step 5: Download Cleaned + Calibrated Data")
            df.reset_index(drop=True,inplace=True)
            with st.expander("View Final calibrated data (Head 50)"):
                    st.dataframe(df.head(50),width="stretch",hide_index=False,
                                column_config={"Timestamp":st.column_config.DatetimeColumn("Timestamp",format="YYYY-MM-DD HH:mm:ss.SSS"),
                                                "Time":st.column_config.DatetimeColumn("Time",format="HH:mm:ss.SSS")})
            


            st.header("View final calibrated data")
            st.caption("Extremely downsampled for speed. Just make sure values seem reasonable")
            step=10000 if len(df)>100000 else 100
            accel=df.iloc[::step]
            mag=df.loc[df["magX"].notna(),["Timestamp",'index_val',"magX","magY","magZ"]]
            mag=mag[::step]
            depth=df.loc[df["Depth"].notna(),["Timestamp","Depth",'index_val']]
            depth=depth[::step]
            temperature=df.loc[df["Temp"].notna(),["Timestamp","Temp",'index_val']]
            temperature=temperature[::step]
            fig=make_subplots(rows=4,cols=1,shared_xaxes=False,vertical_spacing=0.04,subplot_titles=["Acceleration","Magnetometer","Depth","Temperature"])
            fig.add_trace(go.Scatter(x=accel["Timestamp"],y=accel["accX"],name="accX",line=dict(color="blue"),mode="lines"),row=1,col=1)
            fig.add_trace(go.Scatter(x=accel["Timestamp"],y=accel["accY"],name="accY",line=dict(color="red"),mode="lines"),row=1,col=1)
            fig.add_trace(go.Scatter(x=accel["Timestamp"],y=accel["accZ"],name="accZ",line=dict(color="green"),mode="lines"),row=1,col=1)
            fig.add_trace(go.Scatter(x=mag["Timestamp"],y=mag["magX"],name="magX",line=dict(color="blue"),mode="lines"),row=2,col=1)
            fig.add_trace(go.Scatter(x=mag["Timestamp"],y=mag["magY"],name="magY",line=dict(color="red"),mode="lines"),row=2,col=1)
            fig.add_trace(go.Scatter(x=mag["Timestamp"],y=mag["magZ"],name="magZ",line=dict(color="green"),mode="lines"),row=2,col=1)
            if not depth.empty: fig.add_trace(go.Scatter(x=depth["Timestamp"],y=depth["Depth"],name="Depth",mode="lines"),row=3,col=1)
            if not temperature.empty: fig.add_trace(go.Scatter(x=temperature["Timestamp"],y=temperature["Temp"],name="Temperature",mode="lines"),row=4,col=1)
            fig.update_layout(height=850,hovermode="x unified",margin=dict(t=60,l=50,r=20,b=30))
            fig.update_yaxes(autorange="reversed",row=3,col=1)
            if not df.empty: add_night_shading(fig,accel["Timestamp"].min(),accel["Timestamp"].max(),rows=4)
            st.plotly_chart(fig)



            # WRITE TO METADATA FILE
            try:
                metadata=pd.read_csv(METADATA_FILE)
            except FileNotFoundError:
                metadata=pd.DataFrame(columns=METADATA_COLUMNS)
            metadata=metadata.reindex(columns=METADATA_COLUMNS)
            if df.empty:
                st.error("Cannot save metadata: the deployment contains no data.")
                st.stop()
            timestamps=pd.to_datetime(df["Timestamp"],errors="raise")
            # Check if metadata for this deployment already exists
            exists=metadata["deployment_id"].eq(selected.stem)

            if exists.any():
                st.warning(f"Metadata for {selected.stem} already exists. Overwriting.")

            new_metadata={
                "deployment_id":selected.stem,
                "species":st.session_state.species,
                "start_time":timestamps.min(),
                "end_time":timestamps.max(),
                "n_rows":len(df),
                "sampling_frequency":st.session_state.tag_frequency,
                "duration_hours":(timestamps.max()-timestamps.min()).total_seconds()/3600
            }

            # Check if metadata for this deployment already exists, then make new file or concatenate rows
            remaining=metadata.loc[~exists].copy()
            if remaining.empty:
                metadata=pd.DataFrame([new_metadata],columns=METADATA_COLUMNS)
            else:
                metadata=pd.concat([remaining,pd.DataFrame([new_metadata])],ignore_index=True)

            metadata.to_csv(METADATA_FILE,index=False)
            st.session_state.metadata_saved=True
            st.success(f"Metadata file updated with {selected.stem}.")


            # WRITE FINAL DATA TO PARQUET
            st.success("Auto-saving parquet to cache folder. Standby...")

            # Prepare CSV and Parquet for download
            csv=df.to_csv(index=False).encode('utf-8')
            pq=df.to_parquet(index=False)

            with st.spinner("Saving parquet to cache folder..."):
                df.to_parquet(path=f"{CACHE_DIR}/{selected.stem}.processed.parquet",index=False)
            st.caption("Processed file automatically saved to parquet in Cache DIR")

            down1,down2,down3=st.columns([2,2,6])
            with down1: st.download_button("Download Final Data File (csv)",
                            data=csv,
                            file_name=f"{selected.stem}_CLEAN.csv",
                            key="final_download_btn_csv",
                            icon=":material/download:")
            with down2: st.download_button("Download Final Data File (parquet)",
                            data=pq,
                            file_name=f"{selected.stem}.parquet",
                            key="final_download_btn_pq",
                            icon=":material/download:")

            st.divider()
            st.header("DONE! Move to page 2 to set orientation and calculate activity metrics.")