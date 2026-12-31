# SPACE SIGHT AI

### Geospatial Environmental Intelligence & Seasonal Prediction for Chandigarh

SPACE SIGHT AI is a geospatial environmental analysis project focused on studying seasonal and historical variations in vegetation, land surface temperature, and environmental stress across a selected study region in Chandigarh, India.

The project includes an interactive Streamlit dashboard for exploring historical satellite-derived indicators, seasonal patterns, environmental stress. It also has model-based temperature predictions.

## Dashboard Features

### 1. Overview

- Summary of the study area and analysis period.
- Overview of the available environmental datasets.
- Historical spatial visualisation of NDVI, NDBI, and land surface temperature.

### 2. Historical Trends

- Historical trends in vegetation index (NDVI).
- Changes in built-up area indicator (NDBI).
- Historical land surface temperature (LST) trends.
- Visual comparison of environmental indicators over time.

### 3. Seasonal Analysis

- Seasonal NDVI comparisons.
- Seasonal land surface temperature comparisons.
- Analysis across Winter, Pre-monsoon, Monsoon, and Post-monsoon seasons.

### 4. Environmental Stress

- Historical vegetation and thermal stress analysis.
- Combined environmental stress indicators.
- Environmental stress category distribution.
- Spatial visualisation of environmental stress.
- Historical environmental stress trends.

### 5. Winter 2026 Predictions

- Model-based Winter 2026 land surface temperature predictions.
- Interactive spatial visualisation of predicted temperatures.
- Cell-level prediction information across the study region.

_Predictions represent model estimates, not actual satellite observations._

### 6. Model Performance

- Model evaluation using MAE, RMSE, and R².
- Comparison against a previous-year seasonal baseline.
- Combined spatial-temporal validation results.
- Actual-versus-predicted visualisation.
- Residual analysis and yearly and seasonal error comparisons.

### 7. Dataset Explorer

- Explore available environmental datasets.
- View selected datasets in tabular form.
- Download supported CSV datasets.

## Technology Stack

- **Programming:** Python
- **Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Geospatial Data:** Rasterio
- **Machine Learning:** Scikit-learn
- **Visualisation:** Plotly, Matplotlib

## Study Area and Data

The project analyses a selected geographical region of Chandigarh using:

- Landsat satellite-derived environmental indicators.
- NASA POWER weather data.
- Historical and seasonal processed datasets.

The analysis covers 2015–2025, with a separate model-based Winter 2026 prediction.

## Running the Dashboard

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run app/dashboard.py
```

## Project Limitations

- Satellite-derived indicators are subject to image quality and valid-pixel coverage.
- Weather variables are aggregated at the study-area level.
- Environmental stress categories use exploratory, analyst-defined thresholds.
- Model predictions are estimates and should not be interpreted as observed measurements.
- Model performance can vary across years and seasons.
