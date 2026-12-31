
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD AND ORDER DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

season_order = {
    "Winter": 1,
    "Pre-monsoon": 2,
    "Monsoon": 3,
    "Post-monsoon": 4
}

df["season_order"] = df["season"].map(season_order)

if df["season_order"].isna().any():
    raise ValueError("Unexpected season name found in dataset.")

df = df.sort_values(
    ["cell_id", "year", "season_order"]
).reset_index(drop=True)


# ==========================================
# 3. CREATE PREVIOUS-SEASON FEATURES
# ==========================================

historical_columns = [
    "NDVI_mean",
    "NDBI_mean",
    "LST_mean",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR"
]

for column in historical_columns:
    df[f"previous_{column}"] = (
        df.groupby("cell_id")[column].shift(1)
    )

# The current row's season is known in advance.
# It identifies which upcoming season we are predicting.
season_dummies = pd.get_dummies(
    df["season"],
    prefix="target_season",
    dtype=int
)

df = pd.concat([df, season_dummies], axis=1)

previous_features = [
    f"previous_{column}" for column in historical_columns
]

season_features = list(season_dummies.columns)

feature_columns = (
    previous_features
    + ["latitude", "longitude"]
    + season_features
)

# Remove rows without a previous-season observation.
df = df.dropna(
    subset=feature_columns + ["LST_mean"]
).copy()

print("Usable modelling records:", len(df))


# ==========================================
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

train_df = df[df["year"] <= 2022].copy()
test_df = df[df["year"] >= 2023].copy()

X_train = train_df[feature_columns]
y_train = train_df["LST_mean"]

X_test = test_df[feature_columns]
y_test = test_df["LST_mean"]

print("\nTraining years:", train_df["year"].min(),
      "-", train_df["year"].max())

print("Testing years:", sorted(test_df["year"].unique()))

print("Training records:", len(train_df))
print("Testing records:", len(test_df))


# ==========================================
# 5. TRAIN RANDOM FOREST
# ==========================================

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)


# ==========================================
# 6. BASELINE COMPARISON
# ==========================================

# Baseline: assume next-season LST remains
# equal to the previous season's LST.

baseline_predictions = test_df["previous_LST_mean"].values


# ==========================================
# 7. EVALUATION
# ==========================================

def evaluate(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


train_metrics = evaluate(y_train, train_predictions)

test_metrics = evaluate(y_test, test_predictions)

baseline_metrics = evaluate(y_test, baseline_predictions)


print("\n========================================")
print("SEASONAL RANDOM FOREST MODEL")
print("========================================")

print("\nTRAINING PERFORMANCE")
print(f"MAE:  {train_metrics[0]:.4f} °C")
print(f"RMSE: {train_metrics[1]:.4f} °C")
print(f"R2:   {train_metrics[2]:.4f}")

print("\nTESTING PERFORMANCE")
print(f"MAE:  {test_metrics[0]:.4f} °C")
print(f"RMSE: {test_metrics[1]:.4f} °C")
print(f"R2:   {test_metrics[2]:.4f}")

print("\nBASELINE PERFORMANCE")
print(f"MAE:  {baseline_metrics[0]:.4f} °C")
print(f"RMSE: {baseline_metrics[1]:.4f} °C")
print(f"R2:   {baseline_metrics[2]:.4f}")


# ==========================================
# 8. SAVE PREDICTIONS
# ==========================================

results = test_df[
    ["cell_id", "latitude", "longitude", "year", "season"]
].copy()

results["actual_LST"] = y_test.values
results["predicted_LST"] = test_predictions
results["baseline_LST"] = baseline_predictions
results["prediction_error"] = (
    results["actual_LST"] - results["predicted_LST"]
)

prediction_file = REPORT_DIR / "seasonal_lst_predictions.csv"

results.to_csv(prediction_file, index=False)


# ==========================================
# 9. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

importance.to_csv(
    REPORT_DIR / "seasonal_feature_importance.csv",
    index=False
)

print("\nTOP FEATURES")
print(importance.head(10).to_string(index=False))


# ==========================================
# 10. ACTUAL VS PREDICTED PLOT
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.15
)

minimum = min(y_test.min(), test_predictions.min())
maximum = max(y_test.max(), test_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual LST (°C)")
plt.ylabel("Predicted LST (°C)")
plt.title("Seasonal LST: Actual vs Predicted")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "seasonal_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ==========================================
# 11. RESIDUAL ANALYSIS
# ==========================================

residuals = y_test.values - test_predictions

plt.figure(figsize=(8, 6))

plt.scatter(
    test_predictions,
    residuals,
    alpha=0.15
)

plt.axhline(0, linestyle="--")

plt.xlabel("Predicted LST (°C)")
plt.ylabel("Residual (°C)")
plt.title("Seasonal LST Residual Analysis")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "seasonal_residual_analysis.png",
    dpi=300
)

plt.close()


# ==========================================
# 12. SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns
    },
    MODEL_DIR / "seasonal_lst_random_forest.joblib"
)

print("\n========================================")
print("SEASONAL MODELLING COMPLETED")
print("========================================")

print("Predictions saved:", prediction_file)
print("Feature importance saved.")
print("Evaluation plots saved.")
print("Trained model saved.")
