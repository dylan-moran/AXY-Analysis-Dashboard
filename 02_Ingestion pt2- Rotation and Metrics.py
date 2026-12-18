from pathlib import Path
import json
import streamlit as st
from pandas import read_parquet
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.app_helpers import deployment_sidebar,initialize,selected_deployment,load_selected_parquet
from src.config import CACHE_DIR
from src.metrics import BASE_ORIENTATIONS,apply_sensor_orientation,add_row_level_metrics
from src.plotting import plot_sample,rotation_qc_figure,rotation_qc_figures,save_rotation_qc_images, orientation_preview_figure


# GLOBAL VARS
if "rotations_applied" not in st.session_state: st.session_state.rotations_applied=False


# PAGE INIT
st.set_page_config(page_title="Simple Activity Metrics",layout="wide")
initialize();
deployment_sidebar();
st.title("Simple Activity Metrics and Processing")

# SELECTED DEPLOYMENT + CHECKS
selected=selected_deployment()
if selected is None:st.stop()
selected=Path(selected);
processed_path=Path(CACHE_DIR)/f"{selected.stem}.processed.parquet"
if not processed_path.exists():
    st.error(f"Processed deployment not found: {processed_path}");st.stop()
st.write(f"Deployment: `{selected.stem}`")

st.info("We will rotate the tag to match the shark's orientation. (Approximately...not pitch/roll corrected yet)")
or1,or2,or3=st.columns([6,2,6])
with or1:st.image("img/AXY_orientation.png",width=400)
with or2:st.image("img/Right_arrow.png",width=100)
with or3:st.image("img/Shark_Orientation.png",width=400)

if st.button("Check orientation"):
    st.session_state["pg2_input_df"]=load_selected_parquet(selected,which_parquet="processed")

if "pg2_input_df" not in st.session_state:
    st.info("Load the deployment to inspect its orientation before selecting the manufacturer position.")
    st.stop()



df=st.session_state["pg2_input_df"]
df['deployment_id']=selected.stem
fs=1/(df['t'].iloc[5]-df['t'].iloc[4])
fs=round(fs)
st.metric("Sample Frequency (Hz)",value=fs)

st.success("Look at accXYZ values for orientation shown by AXY manual. It may take a few seconds for the plot to load...")
if len(df)>100000:
    preview_data=df[1000:11000]
else:
    preview_data=df
orientation_preview=go.Figure()
orientation_preview.add_trace(go.Scatter(x=preview_data["Timestamp"], y=preview_data["accX"], marker=dict(color="red"),name="accX"))
orientation_preview.add_trace(go.Scatter(x=preview_data["Timestamp"], y=preview_data["accY"], marker=dict(color="green"),name="accY"))
orientation_preview.add_trace(go.Scatter(x=preview_data["Timestamp"], y=preview_data["accZ"], marker=dict(color="blue"),name="accZ"))

orient1,orient2=st.columns(2)
with orient1:st.image("img/AXY_orientation.png")
with orient2: st.plotly_chart(orientation_preview)

position=st.selectbox("Manufacturer orientation",list(BASE_ORIENTATIONS),format_func=lambda x:f"Position {x}")

with st.expander("Preview input data"):
    st.dataframe(preview_data.head(50))

if st.button("Apply rotations",type="primary"):
    plot_cols=[c for c in ["Timestamp","accX","accY","accZ","magX","magY","magZ"] if c in df.columns]
    st.session_state.before=plot_sample(df[plot_cols].copy())
    df=apply_sensor_orientation(df,position)
    df_after_rot=df[1000:11000]
    after_rot=go.Figure()
    after_rot.add_trace(go.Scatter(x=df_after_rot['Timestamp'],y=df_after_rot['accX_rot'], marker=dict(color="red"),name="accX_rot"))
    after_rot.add_trace(go.Scatter(x=df_after_rot['Timestamp'],y=df_after_rot['accY_rot'], marker=dict(color="blue"),name="accY_rot"))
    after_rot.add_trace(go.Scatter(x=df_after_rot['Timestamp'],y=df_after_rot['accZ_rot'], marker=dict(color="green"),name="accZ_rot"))
    after_rot.update_layout(title="After Rotation - Acceleration (mag not pictured)")
    st.plotly_chart(after_rot)
    st.success(f"Rotations applied {BASE_ORIENTATIONS[position]}.     Dont worry if they dont allign perfectly to 1/0/0. That is slight error in pitch/roll from tag placement :)")
    st.session_state.rotations_applied=True

if st.session_state.rotations_applied==True:
    if st.button("Calculate metrics"):
        df=add_row_level_metrics(df,sample_hz=fs,static_seconds=2) # Calculate Static/dyn acc, ODBA, VeDBA, Pitch, Roll, Heading
        st.caption("Static and Dynamic Acceleration have been seperated on 2s windows from rotated accXYZ channels")
        st.caption("Metrics Calculated: ODBA, VeDBA, Pitch, Roll, Heading (and tilt-compensated), 5-second depth change")


        metrics_plot = make_subplots(
            rows=3,
            cols=1,
            subplot_titles=["ODBA/VeDBA", "Heading", "Pitch/Roll"],
            )
        metrics_plot.add_trace(go.Scatter(x=df['t'],y=df["ODBA"].dropna(), name="ODBA", marker_color="blue"), row=1, col=1)
        metrics_plot.add_trace(go.Scatter(x=df['t'],y=df["VeDBA"].dropna(), name="VeDBA", marker_color="green"), row=1, col=1)
        metrics_plot.add_trace(go.Scatter(x=df['t'],y=df["heading_mag"].dropna(), name="Heading (non-tilt)", marker_color="orange"), row=2, col=1)
        metrics_plot.add_trace(go.Scatter(x=df['t'],y=df["heading_tilt"].dropna(), name="Heading (tilt-compensated)", marker_color="green"), row=2, col=1)
        metrics_plot.add_trace(go.Scatter(x=df['t'],y=df["pitch"], name="Pitch", marker_color="green"), row=3, col=1)
        metrics_plot.add_trace(go.Scatter(x=df['t'],y=df["roll"], name="Roll", marker_color="red"), row=3, col=1)

        st.plotly_chart(metrics_plot)





        # INSPECT ROTATIONS (saved plots)
        after_cols=[c for c in ["Timestamp","accX_rot","accY_rot","accZ_rot","magX_rot","magY_rot","magZ_rot"] if c in df.columns]
        after=plot_sample(df[after_cols].copy())
        qc_dir=Path(CACHE_DIR)/"rotation_qc"/selected.stem
        figures=rotation_qc_figures(st.session_state.before,after)
        save_rotation_qc_images(figures,qc_dir)
        st.success(f"Rotation QC plots saved to {qc_dir}")

        st.dataframe(df.head(50))

        # SAVE DATA TO PARQUETS (with calculated metrics)
        metrics_path=Path(CACHE_DIR)/f"{selected.stem}.metrics.parquet"
        df.to_parquet(metrics_path,index=False)

        # SAVE METADATA TO JSON
        metadata={"deployment":selected.stem,
                  "manufacturer_position/rotation applied":f"{int(position)} / {BASE_ORIENTATIONS[position]}",
                  "sample_hz":fs,
                  "static_window_seconds":2}
        (Path(CACHE_DIR)/f"{selected.stem}.metrics_info.json").write_text(json.dumps(metadata,indent=2))

        st.session_state["metrics_qc_deployment"]=selected.stem
        st.session_state["metrics_qc_figures"]=figures
        st.success(f"Saved {metrics_path.name}")
        st.caption("Pitch and roll do not correct for small exact tag orientation. \n" \
            "Rotations are applied in 90 degree steps")