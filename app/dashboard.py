
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="SPACE SIGHT AI",
    page_icon="🛰️",
    layout="wide"
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "reports" / "ml_dataset.csv"

# Load data
df = pd.read_csv(DATA_PATH)

# Dashboard heading
st.title("🛰️ SPACE SIGHT AI")
st.subheader("Historical Geospatial Intelligence & Predictive Environmental Analysis")

st.markdown("""
**Study Area:** Chandigarh, India  
**Analysis Period:** 2015–2025  
**Data Sources:** Landsat 8 Satellite Imagery & NASA POWER
""")

st.divider()

# Key statistics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Years Analysed", "11")
col2.metric("Study Area", "Chandigarh")
col3.metric("Spatial Observations", "51,282")
col4.metric("ML Algorithm", "Random Forest")

st.divider()

# Environmental trends
st.header("Environmental Trends")

selected_metric = st.selectbox(
    "Select environmental indicator",
    ["LST_mean", "NDVI_mean", "NDBI_mean"]
)

metric_labels = {
    "LST_mean": "Mean Land Surface Temperature (°C)",
    "NDVI_mean": "Mean Vegetation Index",
    "NDBI_mean": "Mean Built-up Index"
}

fig = px.line(
    df,
    x="year",
    y=selected_metric,
    markers=True,
    title=metric_labels[selected_metric]
)

fig.update_layout(
    xaxis_title="Year",
    yaxis_title=metric_labels[selected_metric],
    template="plotly_white"
)

st.plotly_chart(fig, width="stretch")

st.divider()

st.header("Historical Dataset")

st.dataframe(df, width="stretch")

st.caption(
    "SPACE SIGHT AI | Geospatial Machine Learning Project | 2015–2025"
)
