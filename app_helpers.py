from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .config import CACHE_DIR, DATA_DIR, METADATA_FILE, ensure_directories
from .io import list_deployment_files


def initialize() -> None:
    ensure_directories()


def deployment_sidebar():
    files = list_deployment_files(DATA_DIR)
    if not files:
        st.sidebar.warning(f"No CSV/TXT files found in `{DATA_DIR}`.")
        return None
    options = {str(p.relative_to(DATA_DIR)): p for p in files}
    labels = list(options)
    saved = st.query_params.get("deployment") or st.session_state.get("global_deployment", labels[0])
    if saved not in labels:
        saved = labels[0]
    chosen = st.sidebar.selectbox("Deployment", labels, index=labels.index(saved))
    st.session_state["global_deployment"] = chosen
    st.session_state["selected_deployment_path"] = str(options[chosen])
    st.query_params["deployment"] = chosen
    return options[chosen]


def selected_deployment():
    path = st.session_state.get("selected_deployment_path")
    return Path(path) if path else deployment_sidebar()



def load_selected_parquet(path: Path,which_parquet="metrics") -> dict:
    with st.spinner(f"Loading cached {path.name}..."):
        return load_cached_deployment(path, which_parquet=which_parquet)

def load_cached_deployment(path: Path,which_parquet=None) -> dict:
    """ which_parquet options: [metrics, 5sec_summary,metadata]"""
    cache_path = CACHE_DIR / f"{path.stem}.{which_parquet}.parquet"
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached file not found: {cache_path}")
    df = pd.read_parquet(cache_path)
    return df

