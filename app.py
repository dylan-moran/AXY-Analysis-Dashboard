from __future__ import annotations

import streamlit as st

from src.app_helpers import initialize
from src.config import CACHE_DIR, DATA_DIR, DISPLAY_TIMEZONE, INPUT_TIMEZONE


st.set_page_config(page_title="Shark AXY Analysis", page_icon="🦈", layout="wide")
initialize()

st.title("Shark AXY Analysis")
st.subheader("Exploratory analysis of shark accelerometer deployments")
st.write(
    "Use the pages in the sidebar to ingest deployments, calculate movement metrics, "
    "review burst events, and explore activity data."
)

st.info("INFO Tab")

col1, col2, col3 = st.columns(3)
col1.metric("Raw data directory", str(DATA_DIR))
col2.metric("Cache directory", str(CACHE_DIR))
col3.metric("Display timezone", DISPLAY_TIMEZONE)
st.caption("Change your directories in /src/config.py")

st.markdown("### Processing Pathway")
"Step 0: Convert raw .ard from XManager to csv, then place the .csv in ~/data/raw. **You may need to restart the app if new files are added**"
"Step 1: 'Ingestion pt1' ingests, hard-iron calibrates, and trims deployment. Output file autosaves to ~/data/cache/_____.processed.parquet"
"Step 2: 'Ingestion pt2' rotates tag orientation to shark-relative and calculates row-level activity metrics across entire deployment. Output file autosaves to ~/data/cache/_____.metrics.parquet"
"Step 3: Explore data using Pages 3-7. *Note: some functions may require a window summary of activities (pg3) to run behavior analyses*"


