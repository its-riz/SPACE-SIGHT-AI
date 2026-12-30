# SPACE SIGHT AI

### Historical Geospatial Intelligence and Predictive Environmental Analysis of Chandigarh

## Overview

SPACE SIGHT AI is a Python-based geospatial analysis and machine learning project that uses historical satellite imagery and environmental datasets to study geographical and environmental changes in Chandigarh, India.

The project analyses satellite data from 2015–2025 to investigate vegetation patterns, built-up area indicators and land surface temperature variations. It combines remote sensing, geospatial data processing, environmental data integration and machine learning to identify historical spatial patterns and estimate land surface temperature.

**Project Scope:** Chandigarh, India  
**Study Period:** 2015–2025  
**Project Type:** Offline Geospatial Analysis and Machine Learning

## Key Features

- **Satellite Data Processing:** Processes historical Landsat satellite imagery using cloud masking, scaling and annual median compositing.
- **Vegetation Analysis:** Calculates NDVI (Normalized Difference Vegetation Index) to examine vegetation patterns.
- **Urbanisation Indicators:** Calculates NDBI (Normalized Difference Built-up Index) to investigate built-up surface patterns.
- **Temperature Analysis:** Extracts and analyses Land Surface Temperature (LST).
- **Environmental Data Integration:** Integrates NASA POWER meteorological data, including air temperature, relative humidity and precipitation.
- **Historical Trend Analysis:** Compares annual environmental indicators across the 2015–2025 study period.
- **Spatial Feature Engineering:** Divides satellite rasters into 10 × 10 pixel blocks and extracts aggregated environmental features for spatial analysis.
- **Spatial Dataset Generation:** Creates a structured machine learning dataset containing 51,282 spatial observations across 11 years.
- **Random Forest Regression:** Implements a Random Forest Regressor to estimate land surface temperature using vegetation, built-up and meteorological features.
- **Model Evaluation:** Evaluates model performance using MAE, RMSE and R² score.
- **Feature Importance Analysis:** Examines the relative contribution of environmental variables to model predictions.
- **Spatial and Temporal Validation:** Tests model performance on unseen geographical cells and separately on later years.
- **Spatial Visualisation:** Generates geographical visualisations and model evaluation plots to investigate environmental patterns and prediction errors.

## Machine Learning Implementation

**Algorithm:** Random Forest Regression

**Target Variable:** LST_mean

**Input Features:**

- NDVI_mean
- NDBI_mean
- T2M
- RH2M
- PRECTOTCORR

### Model Performance

Two separate validation experiments were conducted.

| Evaluation Metric | Spatial Validation | Temporal Validation |
| ----------------- | -----------------: | ------------------: |
| MAE               |           0.9688°C |            2.5248°C |
| RMSE              |           1.2567°C |            3.0015°C |
| R² Score          |             0.7552 |              0.1486 |

**Spatial Validation:** The model was evaluated on geographical grid cells excluded from training. It achieved an R² score of 0.7552, indicating that it captured a substantial proportion of the variation in the held-out spatial observations.

**Temporal Validation:** The model was trained on data from 2015–2023 and tested on 2024–2025. Its R² score decreased to 0.1486, indicating limited generalisation to later years.

### Feature Importance

The Random Forest model reported the following feature importance values:

| Feature     | Importance |
| ----------- | ---------: |
| NDVI_mean   |     52.54% |
| PRECTOTCORR |     17.43% |
| RH2M        |     14.24% |
| NDBI_mean   |     13.54% |
| T2M         |      2.25% |

NDVI_mean was the most influential feature in the trained model. These values represent predictive importance within this particular model and should not be interpreted as causal relationships.

## Technologies and Tools

- Python
- Pandas
- NumPy
- Rasterio
- Scikit-learn
- Matplotlib
- Seaborn
- Google Earth Engine (satellite data acquisition)
- Landsat 8 Collection 2 Level-2
- NASA POWER API / Dataset

## Skills Developed

Through this project, I developed practical experience in:

- Geospatial data processing and raster analysis.
- Remote sensing fundamentals and satellite imagery interpretation.
- Calculating and interpreting NDVI, NDBI and Land Surface Temperature.
- Data cleaning, preprocessing and feature engineering.
- Integrating satellite imagery with meteorological datasets.
- Spatial aggregation and grid-based feature extraction.
- Historical environmental trend analysis.
- Machine learning dataset preparation and model development.
- Implementing Random Forest Regression using Scikit-learn.
- Evaluating regression models using MAE, RMSE and R².
- Interpreting feature importance and model prediction errors.
- Understanding spatial and temporal validation challenges.
- Spatial data visualisation using Python.
- Working with Google Earth Engine for satellite data acquisition.
- Organising and developing a modular Python project.

## Current Limitations

- **Geographical Coverage:** The current implementation focuses exclusively on Chandigarh. Its findings cannot automatically be generalised to other geographical regions.

- **Offline Data Processing:** The current pipeline operates on pre-downloaded satellite imagery and environmental datasets. It does not provide live satellite monitoring or automatic real-time updates.

- **Temporal Resolution:** Annual median satellite composites summarise multiple observations into annual representations, reducing seasonal and individual-scene information.

- **Meteorological Data Aggregation:** NASA POWER weather variables are represented by annual averages and repeated across spatial cells within each year. They do not capture local, cell-level weather variation.

- **Spatial Aggregation:** The 10 × 10 pixel grid approach reduces computational complexity but can conceal fine-scale environmental variations within individual grid cells.

- **Temporal Generalisation:** The Random Forest model performed considerably better in spatial validation (R² = 0.7552) than in temporal validation (R² = 0.1486). Its ability to generalise to later years is therefore limited.

- **Limited Historical Period:** The dataset covers only 11 annual periods. Although it contains 51,282 spatial observations, the number of independent annual periods remains small.

- **Dataset Comparability:** Differences in satellite observation dates, seasonal coverage and annual compositing may affect comparisons between years. The original scene-level acquisition dates have not yet been verified.

- **Prediction Scope:** The current model estimates LST using observed environmental inputs. It does not independently forecast future temperatures or future urban expansion.

- **Model Scope:** The current implementation uses Random Forest Regression. Further model comparisons, hyperparameter optimisation and additional validation are needed before making stronger predictive claims.

## Future Scope

### Future Scope

- **Deep Learning Integration:** Explore LSTM and GRU architectures for improved temporal modelling and prediction of land surface temperature.
- **Higher Temporal Resolution:** Incorporate monthly and seasonal satellite observations and corresponding meteorological data to capture short-term environmental variations.
- **Extended Geographical Coverage:** Expand the analysis beyond Chandigarh to other Indian cities and urban regions.
- **Advanced Predictive Modelling:** Investigate additional machine-learning and deep-learning approaches to improve spatial and temporal generalisation.
- **Urban Environmental Intelligence:** Further investigate relationships between urban expansion, vegetation dynamics and land surface temperature to support environmental monitoring and urban planning.

## Machine Learning Implementation

**Algorithm:** Random Forest Regression

**Target Variable:** LST_mean

**Input Features:**

- NDVI_mean
- NDBI_mean
- T2M
- RH2M
- PRECTOTCORR

### Model Performance

Two separate validation experiments were conducted.

| Evaluation Metric | Spatial Validation | Temporal Validation |
| ----------------- | -----------------: | ------------------: |
| MAE               |           0.9688°C |            2.5248°C |
| RMSE              |           1.2567°C |            3.0015°C |
| R² Score          |             0.7552 |              0.1486 |

**Spatial Validation:** The model was evaluated on geographical grid cells excluded from training. It achieved an R² score of 0.7552, indicating that it captured a substantial proportion of the variation in the held-out spatial observations.

**Temporal Validation:** The model was trained on data from 2015–2023 and tested on 2024–2025. Its R² score decreased to 0.1486, indicating limited generalisation to later years.

### Feature Importance

The Random Forest model reported the following feature importance values:

| Feature     | Importance |
| ----------- | ---------: |
| NDVI_mean   |     52.54% |
| PRECTOTCORR |     17.43% |
| RH2M        |     14.24% |
| NDBI_mean   |     13.54% |
| T2M         |      2.25% |

NDVI_mean was the most influential feature in the trained model. These values represent predictive importance within this particular model and should not be interpreted as causal relationships.

### Expanding-Window Temporal Validation

To further investigate temporal generalisation, an expanding-window validation experiment was conducted. The model was progressively trained on historical observations from 2015 onward and evaluated on the subsequent year, from 2020 through 2025.

The experiment revealed considerable variation in predictive performance across testing years, with R² scores ranging from -2.1056 to 0.5565.

This indicates that the model's ability to generalise to unseen years is inconsistent and that temporal relationships between environmental variables and land surface temperature may vary over time.

**Key Finding:** The model demonstrated stronger spatial generalisation than temporal generalisation, highlighting the need for higher-frequency time-series data and further investigation using Deep Learning architectures such as LSTM and GRU.

## Project Objective

The long-term objective of SPACE SIGHT AI is to develop a scalable geospatial intelligence platform that combines satellite imagery, environmental datasets and machine learning to support the analysis of geographical and environmental changes.

**Current Milestone:** Completed historical geospatial analysis, spatial feature extraction, machine learning dataset generation, Random Forest Regression and spatial and temporal model evaluation for Chandigarh (2015–2025).
