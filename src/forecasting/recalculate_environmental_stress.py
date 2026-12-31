
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

OUTPUT_DATA = REPORTS / "environmental_stress_dataset_corrected.csv"
OUTPUT_SUMMARY = REPORTS / "historical_environmental_stress_summary_corrected.csv"
OUTPUT_SPATIAL = REPORTS / "historical_spatial_stress_corrected.csv"
OUTPUT_TREND = REPORTS / "yearly_environmental_stress_trend_corrected.csv"

OUTPUT_MAP = REPORTS / "corrected_latest_environmental_stress_map.png"
OUTPUT_TREND_PLOT = REPORTS / "corrected_historical_environmental_stress_trend.png"


# ============================================================
# 2. LOAD DATA AND EXCLUDE 2015
# ============================================================

print("Loading seasonal spatial dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original dataset:", df.shape)

df = df[df["year"] >= 2016].copy()

print("Dataset after excluding 2015:", df.shape)

if df.empty:
    raise ValueError("No records remain after excluding 2015.")

# Check required columns
required = [
    "cell_id", "latitude", "longitude",
    "year", "season", "NDVI_mean", "LST_mean"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Remove rows with invalid indicator values
df = df[
    np.isfinite(df["NDVI_mean"])
    & np.isfinite(df["LST_mean"])
].copy()


# ============================================================
# 3. CALCULATE LEAVE-ONE-YEAR-OUT BASELINES
# ============================================================

# ============================================================
# 3. CALCULATE LEAVE-ONE-YEAR-OUT BASELINES
# ============================================================

print("\nCalculating historical seasonal baselines...")

# Group by spatial cell and season.
# Each observation is compared against the other years,
# excluding the observation's own year.

groups = df.groupby(
    ["cell_id", "season"],
    sort=False
).groups

processed_groups = []

for (cell_id, season), indices in groups.items():

    group = df.loc[indices].copy()

    for column, prefix in [
        ("NDVI_mean", "NDVI"),
        ("LST_mean", "LST")
    ]:

        values = group[column].to_numpy(dtype=float)

        reference_medians = []
        reference_stds = []

        for i in range(len(values)):

            reference = np.delete(values, i)
            reference = reference[np.isfinite(reference)]

            if len(reference) < 2:
                reference_medians.append(np.nan)
                reference_stds.append(np.nan)
                continue

            reference_medians.append(np.median(reference))
            reference_stds.append(np.std(reference, ddof=1))

        group[f"{prefix}_reference_median"] = reference_medians
        group[f"{prefix}_reference_std"] = reference_stds

    processed_groups.append(group)

df = pd.concat(processed_groups, ignore_index=True)

# Calculate positive vegetation and thermal anomalies.

EPSILON = 1e-6

df["vegetation_stress"] = np.where(
    df["NDVI_reference_std"] > EPSILON,
    np.maximum(
        (df["NDVI_reference_median"] - df["NDVI_mean"])
        / df["NDVI_reference_std"],
        0
    ),
    np.nan
)

df["thermal_stress"] = np.where(
    df["LST_reference_std"] > EPSILON,
    np.maximum(
        (df["LST_mean"] - df["LST_reference_median"])
        / df["LST_reference_std"],
        0
    ),
    np.nan
)

df["combined_stress_index"] = (
    df["vegetation_stress"] + df["thermal_stress"]
) / 2

df.loc[
    df[["vegetation_stress", "thermal_stress"]].isna().any(axis=1),
    "combined_stress_index"
] = np.nan

# ============================================================
# 4. ASSIGN EXPLORATORY STRESS CATEGORIES
# ============================================================

print("\nAssigning stress categories...")

def classify_stress(value):

    if pd.isna(value):
        return "Insufficient baseline"

    if value < 0.5:
        return "Low"

    elif value < 1.0:
        return "Moderate"

    elif value < 2.0:
        return "High"

    else:
        return "Very High"


df["stress_category"] = df["combined_stress_index"].apply(
    classify_stress
)

# These are analyst-defined exploratory thresholds,
# not official environmental-risk standards.


# ============================================================
# 5. SAVE THE COMPLETE STRESS DATASET
# ============================================================

df.to_csv(OUTPUT_DATA, index=False)

print("\nCorrected stress dataset saved.")


# ============================================================
# 6. HISTORICAL SUMMARY
# ============================================================

summary = (
    df.groupby(["year", "season"])
      .agg(
          mean_vegetation_stress=("vegetation_stress", "mean"),
          mean_thermal_stress=("thermal_stress", "mean"),
          mean_combined_stress=("combined_stress_index", "mean"),
          high_stress_cells=(
              "stress_category",
              lambda x: x.isin(["High", "Very High"]).sum()
          ),
          valid_cells=("cell_id", "nunique")
      )
      .reset_index()
)

summary.to_csv(OUTPUT_SUMMARY, index=False)


# ============================================================
# 7. SPATIAL STRESS SUMMARY
# ============================================================

spatial = (
    df.groupby(["cell_id", "latitude", "longitude"])
      .agg(
          average_vegetation_stress=("vegetation_stress", "mean"),
          average_thermal_stress=("thermal_stress", "mean"),
          average_combined_stress=("combined_stress_index", "mean"),
          high_stress_observations=(
              "stress_category",
              lambda x: x.isin(["High", "Very High"]).sum()
          ),
          valid_observations=("combined_stress_index", "count")
      )
      .reset_index()
)

spatial["high_stress_percentage"] = (
    spatial["high_stress_observations"]
    / spatial["valid_observations"].replace(0, np.nan)
) * 100

spatial = spatial.sort_values(
    "average_combined_stress",
    ascending=False
)

spatial.to_csv(OUTPUT_SPATIAL, index=False)


# ============================================================
# 8. YEARLY ENVIRONMENTAL STRESS TREND
# ============================================================

yearly = (
    df.groupby("year")
      .agg(
          mean_vegetation_stress=("vegetation_stress", "mean"),
          mean_thermal_stress=("thermal_stress", "mean"),
          mean_combined_stress=("combined_stress_index", "mean")
      )
      .reset_index()
)

yearly.to_csv(OUTPUT_TREND, index=False)


# ============================================================
# 9. LATEST SEASON STRESS MAP
# ============================================================

season_order = {
    "Winter": 0,
    "Pre-monsoon": 1,
    "Monsoon": 2,
    "Post-monsoon": 3
}

latest = df.copy()

latest["season_order"] = latest["season"].map(season_order)

latest = latest.sort_values(
    ["year", "season_order"]
)

latest = latest[
    (latest["year"] == latest["year"].max())
    & (latest["season_order"] == latest["season_order"].max())
].copy()

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    latest["longitude"],
    latest["latitude"],
    c=latest["combined_stress_index"],
    cmap="YlOrRd",
    s=12
)

plt.colorbar(
    scatter,
    label="Combined Environmental Stress Index"
)

plt.title(
    f"Environmental Stress — {latest['season'].iloc[0]} "
    f"{latest['year'].iloc[0]}"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()

plt.savefig(OUTPUT_MAP, dpi=300)
plt.close()


# ============================================================
# 10. HISTORICAL STRESS TREND PLOT
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    yearly["year"],
    yearly["mean_vegetation_stress"],
    marker="o",
    label="Vegetation Stress"
)

plt.plot(
    yearly["year"],
    yearly["mean_thermal_stress"],
    marker="o",
    label="Thermal Stress"
)

plt.plot(
    yearly["year"],
    yearly["mean_combined_stress"],
    marker="o",
    label="Combined Stress"
)

plt.title("Historical Environmental Stress Trend (2016–2025)")
plt.xlabel("Year")
plt.ylabel("Mean Stress Index")
plt.xticks(yearly["year"])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_TREND_PLOT, dpi=300)
plt.close()


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n========== ENVIRONMENTAL STRESS ANALYSIS ==========")

print("Analysis period: 2016–2025")
print("Records:", len(df))
print("Unique spatial cells:", df["cell_id"].nunique())
print("Seasons:", sorted(df["season"].unique()))

print("\nMissing stress indicators:")
print(
    df[
        [
            "vegetation_stress",
            "thermal_stress",
            "combined_stress_index"
        ]
    ].isna().sum()
)

print("\nStress category counts:")
print(df["stress_category"].value_counts())

print("\nHighest average stress locations:")
print(spatial.head(10).to_string(index=False))

print("\nYearly stress trends:")
print(yearly.to_string(index=False))

print("\nGenerated files:")
for path in [
    OUTPUT_DATA,
    OUTPUT_SUMMARY,
    OUTPUT_SPATIAL,
    OUTPUT_TREND,
    OUTPUT_MAP,
    OUTPUT_TREND_PLOT
]:
    print(path.relative_to(ROOT))

print("\nEnvironmental stress analysis completed.")
