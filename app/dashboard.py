
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SPACE SIGHT AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


# =========================================================
# 2. DATA LOADING
# =========================================================

@st.cache_data
def load_csv(filename):
    path = REPORTS / filename

    if not path.exists():
        return None

    return pd.read_csv(path)


@st.cache_data
def load_image(filename):
    path = REPORTS / filename

    if path.exists():
        return str(path)

    return None


def show_image(filename, caption=None):
    path = load_image(filename)

    if path:
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"Visualisation not available: {filename}")


def show_dataset(filename, label):
    data = load_csv(filename)

    if data is not None:
        with st.expander(label):
            st.write(f"Rows: {len(data):,}")
            st.dataframe(data, width="stretch")
    else:
        st.warning(f"Dataset not found: {filename}")


def metric_card(label, value, help_text=None):
    st.metric(label, value, help=help_text)


# Load datasets
annual = load_csv("ml_dataset.csv")
seasonal = load_csv("seasonal_spatial_ml_dataset.csv")
stress = load_csv("environmental_stress_dataset_corrected.csv")
stress_summary = load_csv(
    "historical_environmental_stress_summary_corrected.csv"
)
stress_trend = load_csv(
    "yearly_environmental_stress_trend_corrected.csv"
)
predictions = load_csv("next_season_lst_predictions.csv")
combined = load_csv("combined_spatial_temporal_predictions.csv")
errors_year = load_csv("combined_error_by_year.csv")
errors_season = load_csv("combined_error_by_season.csv")
importance = load_csv("seasonal_feature_importance.csv")


# =========================================================
# 3. SIDEBAR
# =========================================================

st.sidebar.title("🌍 SPACE SIGHT AI")
st.sidebar.caption("Geospatial Environmental Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Historical Trends",
        "Seasonal Analysis",
        "Environmental Stress",
        "Winter 2026 Predictions",
        "Model Performance",
        "Dataset Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Study Area:** Chandigarh, India

    **Historical Period:** 2015–2025

    **Satellite Data:** Landsat 8 / Landsat 9

    **Weather Data:** NASA POWER

    **Forecasting:** Random Forest Regression
    """
)


# =========================================================
# 4. HEADER
# =========================================================

st.title("🌍 SPACE SIGHT AI")

st.subheader(
    "Historical Geospatial Intelligence & "
    "Predictive Environmental Analysis"
)

st.markdown(
    """
    An environmental monitoring and predictive analysis
    system studying vegetation condition, land surface
    temperature and environmental stress across Chandigarh.
    """
)

st.divider()


# =========================================================
# 5. OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    metric_card("Study Area", "Chandigarh")
    metric_card("Historical Years", "2015–2025")
    metric_card("Seasonal Observations", "204,459")
    metric_card("Spatial Cells", "4,662")

    st.divider()

    st.subheader("Environmental Indicators")

    a, b, c = st.columns(3)

    with a:
        st.markdown("**NDVI**")
        st.caption("Vegetation condition")

    with b:
        st.markdown("**NDBI**")
        st.caption("Built-up surface index")

    with c:
        st.markdown("**LST**")
        st.caption("Land surface temperature")

    st.divider()

    st.subheader("Historical Spatial Comparison")

    show_image(
        "spatial_comparison.png",
        "Historical spatial comparison of NDVI, NDBI and LST"
    )

    st.divider()

    st.subheader("Annual Environmental Trends")

    if annual is not None:

        selected = st.selectbox(
            "Choose indicator",
            ["NDVI_mean", "NDBI_mean", "LST_mean"]
        )

        labels = {
            "NDVI_mean": "Mean NDVI",
            "NDBI_mean": "Mean NDBI",
            "LST_mean": "Mean LST (°C)"
        }

        fig = px.line(
            annual,
            x="year",
            y=selected,
            markers=True,
            title=labels[selected]
        )

        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, width="stretch")

    else:
        st.warning("Annual dataset unavailable.")


# =========================================================
# 6. HISTORICAL TRENDS
# =========================================================

elif page == "Historical Trends":

    st.header("Historical Environmental Analysis")

    if annual is not None:

        col1, col2 = st.columns(2)

        with col1:
            show_image("NDVI_mean_trend.png", "Annual NDVI trend")
            show_image("NDBI_mean_trend.png", "Annual NDBI trend")

        with col2:
            show_image("LST_mean_trend.png", "Annual LST trend")

        st.divider()

        st.subheader("Explore Historical Indicators")

        indicator = st.selectbox(
            "Select indicator",
            ["NDVI_mean", "NDBI_mean", "LST_mean"]
        )

        fig = px.line(
            annual,
            x="year",
            y=indicator,
            markers=True,
            title=f"Historical {indicator}"
        )

        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Annual Dataset")
        st.dataframe(annual, width="stretch")

    else:
        st.warning("Annual dataset unavailable.")


# =========================================================
# 7. SEASONAL ANALYSIS
# =========================================================

elif page == "Seasonal Analysis":

    st.header("Seasonal Environmental Analysis")

    st.markdown(
        """
        Compare vegetation and surface temperature across
        Winter, Pre-monsoon, Monsoon and Post-monsoon.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        show_image(
            "seasonal_ndvi_comparison.png",
            "Seasonal NDVI comparison, 2015–2025"
        )

    with col2:
        show_image(
            "seasonal_lst_comparison.png",
            "Seasonal LST comparison, 2015–2025"
        )

    st.divider()

    if seasonal is not None:

        st.subheader("Interactive Seasonal Trends")

        indicator = st.selectbox(
            "Select seasonal indicator",
            ["NDVI_mean", "NDBI_mean", "LST_mean"]
        )

        summary = (
            seasonal.groupby(["year", "season"])[indicator]
            .mean()
            .reset_index()
        )

        fig = px.line(
            summary,
            x="year",
            y=indicator,
            color="season",
            markers=True,
            title=f"Seasonal {indicator} across Chandigarh"
        )

        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Seasonal Distribution")

        chosen_year = st.selectbox(
            "Choose year",
            sorted(seasonal["year"].unique().tolist())
        )

        year_data = seasonal[seasonal["year"] == chosen_year]

        fig = px.box(
            year_data,
            x="season",
            y="LST_mean",
            color="season",
            title=f"Spatial LST Distribution — {chosen_year}"
        )

        st.plotly_chart(fig, width="stretch")

        with st.expander("View seasonal spatial dataset"):
            st.dataframe(seasonal, width="stretch")

    else:
        st.warning("Seasonal dataset unavailable.")

    st.caption(
        "Winter 2015 has reduced spatial coverage due to "
        "satellite data quality filtering."
    )


# =========================================================
# 8. ENVIRONMENTAL STRESS
# =========================================================

elif page == "Environmental Stress":

    st.header("Environmental Stress Analysis")

    st.markdown(
        """
        Environmental stress is calculated using vegetation
        and thermal anomalies relative to historical
        same-season reference conditions.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        show_image(
            "corrected_latest_environmental_stress_map.png",
            "Corrected historical environmental stress map"
        )

    with col2:
        show_image(
            "corrected_historical_environmental_stress_trend.png",
            "Historical environmental stress trend"
        )

    st.divider()

    if stress_trend is not None:

        st.subheader("Stress Trends")

        numeric_cols = stress_trend.select_dtypes(
            include="number"
        ).columns.tolist()

        possible = [
            c for c in numeric_cols
            if c.lower() != "year"
        ]

        if possible:

            selected = st.selectbox(
                "Choose stress indicator",
                possible
            )

            fig = px.line(
                stress_trend,
                x="year",
                y=selected,
                markers=True,
                title=f"Historical {selected}"
            )

            st.plotly_chart(fig, width="stretch")

        st.dataframe(stress_trend, width="stretch")

    if stress_summary is not None:

        st.subheader("Historical Stress Summary")
        st.dataframe(stress_summary, width="stretch")

    if stress is not None:

        st.subheader("Stress Category Distribution")

        category_columns = [
            c for c in stress.columns
            if "category" in c.lower()
        ]

        if category_columns:

            category = category_columns[0]

            counts = (
                stress[category]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Observations")
            )

            fig = px.bar(
                counts,
                x="Category",
                y="Observations",
                title="Environmental Stress Categories"
            )

            st.plotly_chart(fig, width="stretch")

    st.info(
        """
        Methodology note:

        2015 is excluded from corrected stress calculations
        because its Winter satellite raster has reduced
        quality. Stress thresholds are exploratory,
        analyst-defined categories, not official risk levels.
        """
    )


# =========================================================
# 9. WINTER 2026 PREDICTIONS
# =========================================================

elif page == "Winter 2026 Predictions":

    st.header("Winter 2026 — Predicted Land Surface Temperature")

    st.warning(
        "These are model-generated predictions, not observed "
        "2026 satellite measurements."
    )

    if predictions is not None:

        col1, col2, col3 = st.columns(3)

        metric_card(
            "Predicted Spatial Cells",
            f"{len(predictions):,}"
        )

        metric_card(
            "Mean Predicted LST",
            f"{predictions['predicted_LST'].mean():.2f} °C"
        )

        metric_card(
            "Minimum Predicted LST",
            f"{predictions['predicted_LST'].min():.2f} °C"
        )

        st.divider()

        show_image(
            "next_season_predicted_lst_map.png",
            "Winter 2026 predicted LST spatial map"
        )

        st.subheader("Interactive Spatial Predictions")

        fig = px.scatter_geo(
            predictions,
            lat="latitude",
            lon="longitude",
            color="predicted_LST",
            color_continuous_scale="RdYlBu_r",
            hover_name="cell_id",
            hover_data=["predicted_LST", "previous_observed_LST"],
            projection="mercator",
            title="Predicted LST across spatial cells"
        )

        fig.update_geos(
            fitbounds="locations",
            visible=True
        )

        st.plotly_chart(fig, width="stretch")

        st.subheader("Prediction Distribution")

        fig = px.histogram(
            predictions,
            x="predicted_LST",
            nbins=30,
            title="Distribution of Predicted LST"
        )

        st.plotly_chart(fig, width="stretch")

        with st.expander("View all spatial predictions"):
            st.dataframe(predictions, width="stretch")

    else:
        st.error("Winter 2026 prediction dataset not found.")


# =========================================================
# 10. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.header("Machine Learning Model Evaluation")

    st.subheader("Combined Spatial-Temporal Validation")

    st.markdown(
        """
        The evaluation holds out both spatial cells and
        future years. Training uses data through 2022;
        testing uses 2023–2025 observations from held-out
        spatial cells.
        """
    )

    col1, col2, col3 = st.columns(3)

    metric_card("Random Forest MAE", "2.0607 °C")
    metric_card("Random Forest RMSE", "2.6190 °C")
    metric_card("Random Forest R²", "0.8890")

    st.divider()

    st.subheader("Baseline Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Random Forest",
            "Previous-year seasonal baseline"
        ],
        "MAE": [2.0607, 2.5197],
        "RMSE": [2.6190, 3.1892],
        "R²": [0.8890, 0.8354]
    })

    st.dataframe(comparison, width="stretch")

    fig = px.bar(
        comparison,
        x="Model",
        y=["MAE", "RMSE"],
        barmode="group",
        title="Random Forest vs Baseline Error"
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("Model Prediction Diagnostics")

    col1, col2 = st.columns(2)

    with col1:
        show_image(
            "combined_actual_vs_predicted.png",
            "Actual versus predicted LST"
        )

    with col2:
        show_image(
            "combined_residual_distribution.png",
            "Prediction residual distribution"
        )

    show_image(
        "combined_mae_by_year.png",
        "Mean absolute error by year"
    )

    st.divider()

    if errors_year is not None:

        st.subheader("Error by Year")
        st.dataframe(errors_year, width="stretch")

    if errors_season is not None:

        st.subheader("Error by Season")
        st.dataframe(errors_season, )

    if importance is not None:

        st.subheader("Seasonal Model Feature Importance")

        st.dataframe(importance, width="stretch")

        numeric = importance.select_dtypes(
            include="number"
        ).columns.tolist()

        text_columns = importance.select_dtypes(
            exclude="number"
        ).columns.tolist()

        if numeric and text_columns:

            fig = px.bar(
                importance,
                x=numeric[-1],
                y=text_columns[0],
                orientation="h",
                title="Feature Importance"
            )

            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("Validation Limitations")

    st.markdown(
        """
        - Validation uses observed previous-season predictors.
        - It is a rolling one-step-ahead evaluation, not a
          fixed-origin multi-year forecast.
        - Performance varies by season.
        - Some individual seasonal R² values are negative.
        - Feature importance indicates model reliance,
          not environmental causation.
        """
    )


# =========================================================
# 11. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    st.header("SPACE SIGHT AI — Dataset Explorer")

    datasets = {
        "Annual Environmental Dataset": "ml_dataset.csv",
        "Annual Spatial ML Dataset": "spatial_ml_dataset.csv",
        "Seasonal Spatial ML Dataset": "seasonal_spatial_ml_dataset.csv",
        "Seasonal Weather Dataset": "seasonal_weather_2015_2025.csv",
        "Corrected Environmental Stress": "environmental_stress_dataset_corrected.csv",
        "Winter 2026 Predictions": "next_season_lst_predictions.csv",
        "Combined Validation Predictions": "combined_spatial_temporal_predictions.csv",
        "Year-wise Error Analysis": "combined_error_by_year.csv",
        "Season-wise Error Analysis": "combined_error_by_season.csv"
    }

    selected_name = st.selectbox(
        "Choose a dataset",
        list(datasets.keys())
    )

    filename = datasets[selected_name]

    if filename == "seasonal_weather_2015_2025.csv":
        data_path = ROOT / "data" / "processed" / filename
        data = (
            pd.read_csv(data_path)
            if data_path.exists()
            else None
        )
    else:
        data = load_csv(filename)

    if data is not None:

        st.subheader(selected_name)

        col1, col2 = st.columns(2)

        metric_card("Rows", f"{len(data):,}")
        metric_card("Columns", f"{len(data.columns)}")

        st.dataframe(data, width="stretch")

        st.download_button(
            "Download selected dataset",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )

    else:
        st.error(f"Could not find {filename}")


# =========================================================
# 12. FOOTER
# =========================================================

st.divider()

st.caption(
    "SPACE SIGHT AI | Geospatial Machine Learning Project | "
    "Chandigarh, India | 2015–2026"
)

st.caption(
    "Historical observations and model-generated predictions "
    "are presented separately. Results are subject to dataset "
    "quality and model validation limitations."
)
