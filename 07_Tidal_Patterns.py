from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objs as go

from src.tides import get_tides, summarize_sharkwindows_by_tides
from src.app_helpers import deployment_sidebar, initialize, selected_deployment,load_selected_parquet
from src.config import CACHE_DIR, PROJECT_DIR, METADATA_FILE, DATA_DIR
from src.io import list_deployment_files
from src.plotting import plot_tides


# GLOBAL VARS
if "tides_fetched_for_selected" not in st.session_state: st.session_state["tides_fetched_for_selected"] = False


# START OF PAGE
st.set_page_config(page_title="Tides", layout="wide")
initialize()
deployment_sidebar()
st.title("Tides")
st.info("If new deployment is added, delete 'all_tides.parquet'. Then rerun 'fetch all tides'")
st.caption("All timestamps in this page must be UTC")

if st.button(f"Fetch tides for selected deployment: {selected_deployment().stem}"):
    selected = selected_deployment()
    if selected is None:
        st.stop()
    deployment_metadata = pd.read_csv(METADATA_FILE)
    if selected.stem not in deployment_metadata["deployment_id"].values:
        st.error(f"Deployment {selected.stem} not found in metadata. Please check the metadata file.")
        st.stop()
    selected_metadata_row = deployment_metadata[deployment_metadata["deployment_id"] == selected.stem].iloc[0]
    st.dataframe(selected_metadata_row.to_frame().T, width='stretch', hide_index=True)

    st.session_state["start_time"]=selected_metadata_row["start_time"]
    st.session_state["end_time"]=selected_metadata_row["end_time"]
    start_dt = st.session_state["start_time"]
    end_dt = st.session_state["end_time"]
    try:
        tides_df = get_tides(start_dt, end_dt)
        st.session_state["selected_tides"] = tides_df
        st.success(f"Fetched tides for deployment {selected.stem} from NOAA API. (Timestamp is UTC)")
        st.dataframe(tides_df, width='stretch', hide_index=True)
        st.session_state["tides_fetched_for_selected"] = True
    except ValueError as e:
        st.error(str(e))


if st.session_state["tides_fetched_for_selected"]:
    tides_df = st.session_state["selected_tides"]
    # Calculate metrics for single deployment
    if st.button(f"Calculate tidal activity for {selected_deployment().stem}"):
        selected= selected_deployment()
        try:
            tidal_activity=pd.read_parquet(f"{CACHE_DIR}/{selected.stem}_tidal_activity.parquet")
        except FileNotFoundError:
            st.info(f"Calculating activity metrics over tidal windows for {selected.stem}. This may take a few minutes...")
            data = pd.read_parquet(f"{CACHE_DIR}/{selected.stem}.metrics.parquet")
            st.dataframe(data, width='stretch', hide_index=True)
            tidal_activity = summarize_sharkwindows_by_tides(data,tides_df)
            st.session_state["tidal_activity"] = tidal_activity
            #tidal_activity.to_parquet(f"{CACHE_DIR}/{selected.stem}_tidal_activity.parquet",index=False)
            st.dataframe(tidal_activity, width='stretch', hide_index=True)







if st.button("fetch all tides data"):
    #Read or fetch tides data for all deployments
    try:
        all_tides_df = pd.read_parquet( PROJECT_DIR / "data/tides/all_tides.parquet")
    except FileNotFoundError:
        st.info("Fetching tides for all deployments from NOAA API. This may take a few minutes...")
        rows=[]
        errors=[]
        deployment_metadata=pd.read_csv(METADATA_FILE)

        all_tides_df = pd.DataFrame()
        for index, row in deployment_metadata.iterrows():
            try:
                tides_df = get_tides(row["start_time"], row["end_time"])
                tides_df["deployment_id"] = row["deployment_id"]
                all_tides_df=pd.concat([all_tides_df, tides_df], ignore_index=True)
            except ValueError as e:
                st.error(f"Error fetching tides for deployment {row['deployment_id']}: {str(e)}")

        last_col = all_tides_df.columns[-1]
        all_tides_df = all_tides_df[[last_col] + [col for col in all_tides_df.columns if col != last_col]]
        all_tides_df["Timestamp"]=pd.to_datetime(all_tides_df["Timestamp"])

        all_tides_df.to_parquet("data/tides/all_tides.parquet", index=False)
        st.success("All tides are fetched and saved to `data/tides/all_tides.parquet`.")

    #Set time index values for each deployment for plotting
    tides = all_tides_df.sort_values(["deployment_id", "Timestamp"]).copy()
    tides["value_index"] = tides.groupby("deployment_id").cumcount() + 1 # add index for each deployment
    tides["value_index"] = tides["value_index"]*6.0 # 6 minutes between tide measurements
    tides["water_level"] = pd.to_numeric(tides["water_level"], errors="coerce")

    #Plot tides

    st.plotly_chart(plot_tides(tides))
    with st.expander("View tides data (ALL deployments)"):
        st.dataframe(tides)


leopard_sharks=st.session_state['tidal_activity'] if "tidal_activity" in st.session_state else pd.DataFrame()














"""
# Calculate activity metrics over tidal windows
try:
    shark_tide_windows=pd.read_parquet(f"{CACHE_DIR}/all_sharks_tidal_activity.parquet")
except FileNotFoundError:
    st.info("Calculating activity metrics over tidal windows for all deployments. This may take a few minutes...")
    shark_tide_windows = []
    for path in list_deployment_files(DATA_DIR):
        data = pd.read_parquet(f"{CACHE_DIR}/{path.stem}.metrics.parquet")
        st.info(f"Calculating activity metrics over tidal windows for deployment {path.stem}...")
        new_rows = summarize_sharkwindows_by_tides(data, tides)
        #new_rows = new_rows.dropna(subset="odba_mean")
        if not new_rows.empty:
            shark_tide_windows.append(new_rows)
    shark_tide_windows = (pd.concat(shark_tide_windows, ignore_index=True)
        if shark_tide_windows
        else pd.DataFrame())
    shark_tide_windows.to_parquet(f"{CACHE_DIR}/all_sharks_tidal_activity.parquet",index=False)



if st.button("Recalculate activity metrics over tidal windows"):
    shark_tide_windows = []
    for path in list_deployment_files(DATA_DIR):
        result = load_cached_deployment(path, CACHE_DIR)
        new_rows = summarize_sharkwindows_by_tides(result["processed"], tides)
        new_rows = new_rows.dropna(subset="odba_mean")
        if not new_rows.empty:
            shark_tide_windows.append(new_rows)
    shark_tide_windows = (pd.concat(shark_tide_windows, ignore_index=True)
        if shark_tide_windows
        else pd.DataFrame())
    shark_tide_windows.to_parquet(CACHE_DIR/"shark_tide_windows.parquet",index=False)
    st.success("Activity metrics over tidal windows recalculated and saved to `cache/shark_tide_windows.parquet`.")


with st.expander("Activity metrics ~ tidal windows (ALL deployments)"):
    st.dataframe(shark_tide_windows, width='stretch', hide_index=True)

leopard_sharks=shark_tide_windows[shark_tide_windows["deployment_id"].str.contains("LS|BR")]

st.success("Summary metrics are calculated over 6 minute windows according to fetched tidal data")
"""
odba1,odba2,odba3=st.columns(3)

with odba1:
    st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="odba_median",color="deployment_id",
                            labels={"water_level":"Tidal heigth (m)",
                                    "odba_median":"median ODBA (g)",
                                    "deployment_id":"Deployment ID"},
                            title="ODBA median ~ Tidal height"))

with odba2:
    st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="odba_mean",color="deployment_id",
                            labels={"water_level":"Tidal heigth (m)",
                                    "odba_mean":"mean ODBA (g)",
                                    "deployment_id":"Deployment ID"},
                            title="ODBA mean ~ Tidal height"))
with odba3:
    st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="odba_sd",color="deployment_id",
                            labels={"water_level":"Tidal heigth (m)",
                                    "odba_sd":"ODBA sd (g)",
                                    "deployment_id":"Deployment ID"},
                            title="ODBA sd ~ Tidal height"))



st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="vedba_median",color="deployment_id",
                           labels={"water_level":"Tidal heigth (m)",
                                   "vedba_median":"median VEDBA (g)",
                                   "deployment_id":"Deployment ID"},
                           title="VeDBA median ~ Tidal height"))

st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="vedba_mean",color="deployment_id",
                           labels={"water_level":"Tidal heigth (m)",
                                   "vedba_median":"mean VeDBA (g)",
                                   "deployment_id":"Deployment ID"},
                           title="VeDBA mean ~ Tidal height"))

st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="vedba_sd",color="deployment_id",
                           labels={"water_level":"Tidal heigth (m)",
                                   "vedba_sd":"VeDBA sd (g)",
                                   "deployment_id":"Deployment ID"},
                           title="VeDBA sd ~ Tidal height"))



st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="depth_mean",color="deployment_id",
                           labels={"water_level":"Tidal heigth (m)",
                                   "depth_mean":"mean Depth (m)",
                                   "deployment_id":"Deployment ID"},
                           title="Depth ~ Tidal height"))


st.plotly_chart(px.scatter(leopard_sharks,x="water_level",y="depth_sd",color="deployment_id",
                           labels={"water_level":"Tidal heigth (m)",
                                   "depth_sd":"Depth SD (m)",
                                   "deployment_id":"Deployment ID"},
                           title="Depth SD ~ Tidal height"))

