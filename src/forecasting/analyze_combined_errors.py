
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "combined_spatial_temporal_predictions.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD PREDICTIONS
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["absolute_error"] = df["prediction_error"].abs()

print("Dataset shape:", df.shape)
print("\nYears:", sorted(df["year"].unique()))


# ==========================================
# 3. ERROR BY YEAR
# ==========================================

year_results = df.groupby("year").apply(
    lambda group: pd.Series({
        "MAE": mean_absolute_error(
            group["LST_mean"],
            group["predicted_LST"]
        ),
        "RMSE": np.sqrt(mean_squared_error(
            group["LST_mean"],
            group["predicted_LST"]
        )),
        "Mean_Error": group["prediction_error"].mean()
    }),
    include_groups=False
).reset_index()

print("\n===== ERROR BY YEAR =====")
print(year_results.round(4).to_string(index=False))

year_results.to_csv(
    REPORT_DIR / "combined_error_by_year.csv",
    index=False
)


# ==========================================
# 4. ERROR BY SEASON
# ==========================================

season_results = df.groupby("season").apply(
    lambda group: pd.Series({
        "MAE": mean_absolute_error(
            group["LST_mean"],
            group["predicted_LST"]
        ),
        "RMSE": np.sqrt(mean_squared_error(
            group["LST_mean"],
            group["predicted_LST"]
        )),
        "Mean_Error": group["prediction_error"].mean()
    }),
    include_groups=False
).reset_index()

print("\n===== ERROR BY SEASON =====")
print(season_results.round(4).to_string(index=False))

season_results.to_csv(
    REPORT_DIR / "combined_error_by_season.csv",
    index=False
)


# ==========================================
# 5. ERROR BY YEAR AND SEASON
# ==========================================

year_season_results = df.groupby(
    ["year", "season"]
).apply(
    lambda group: pd.Series({
        "MAE": mean_absolute_error(
            group["LST_mean"],
            group["predicted_LST"]
        ),
        "RMSE": np.sqrt(mean_squared_error(
            group["LST_mean"],
            group["predicted_LST"]
        )),
        "Mean_Error": group["prediction_error"].mean()
    }),
    include_groups=False
).reset_index()

print("\n===== ERROR BY YEAR AND SEASON =====")
print(year_season_results.round(4).to_string(index=False))

year_season_results.to_csv(
    REPORT_DIR / "combined_error_by_year_season.csv",
    index=False
)


# ==========================================
# 6. ERROR BY GEOGRAPHICAL CELL
# ==========================================

cell_results = df.groupby("cell_id").agg(
    MAE=("absolute_error", "mean"),
    Mean_Error=("prediction_error", "mean"),
    Latitude=("latitude", "first"),
    Longitude=("longitude", "first"),
    Records=("prediction_error", "count")
).reset_index()

cell_results = cell_results.sort_values(
    "MAE",
    ascending=False
)

print("\n===== 10 CELLS WITH HIGHEST MAE =====")
print(cell_results.head(10).round(4).to_string(index=False))

print("\n===== 10 CELLS WITH LOWEST MAE =====")
print(
    cell_results.tail(10)
    .sort_values("MAE")
    .round(4)
    .to_string(index=False)
)

cell_results.to_csv(
    REPORT_DIR / "combined_error_by_cell.csv",
    index=False
)


# ==========================================
# 7. ACTUAL VS PREDICTED PLOT
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    df["LST_mean"],
    df["predicted_LST"],
    alpha=0.25
)

minimum = min(
    df["LST_mean"].min(),
    df["predicted_LST"].min()
)

maximum = max(
    df["LST_mean"].max(),
    df["predicted_LST"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual LST (°C)")
plt.ylabel("Predicted LST (°C)")
plt.title("Combined Validation: Actual vs Predicted LST")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "combined_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. RESIDUAL DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 6))

plt.hist(
    df["prediction_error"],
    bins=50,
    edgecolor="black"
)

plt.axvline(0, linestyle="--")

plt.xlabel("Prediction Error (°C)")
plt.ylabel("Frequency")
plt.title("Combined Validation: Residual Distribution")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "combined_residual_distribution.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. MAE BY YEAR PLOT
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    year_results["year"],
    year_results["MAE"],
    marker="o"
)

plt.xlabel("Year")
plt.ylabel("MAE (°C)")
plt.title("Combined Validation: MAE by Year")
plt.xticks(year_results["year"])
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "combined_mae_by_year.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n===== FINAL ERROR ANALYSIS SUMMARY =====")

print("Overall MAE:",
      round(df["absolute_error"].mean(), 4))

print("Overall RMSE:",
      round(np.sqrt(np.mean(df["prediction_error"] ** 2)), 4))

print("Mean prediction error:",
      round(df["prediction_error"].mean(), 4))

print("Maximum absolute error:",
      round(df["absolute_error"].max(), 4))

print("\nAll reports saved in:", REPORT_DIR)
print("Combined error analysis completed.")
