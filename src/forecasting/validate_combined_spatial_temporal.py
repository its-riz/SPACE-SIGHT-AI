
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "combined_spatial_temporal_predictions.csv"
)

RANDOM_STATE = 42


# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

season_order = {
    "Winter": 0,
    "Pre-monsoon": 1,
    "Monsoon": 2,
    "Post-monsoon": 3
}

df["season_order"] = df["season"].map(season_order)

df = df.sort_values(
    ["cell_id", "year", "season_order"]
).reset_index(drop=True)

print("Dataset loaded:", df.shape)


# ==========================================
# 3. CREATE PREVIOUS-SEASON FEATURES
# ==========================================

lag_columns = [
    "NDVI_mean",
    "NDBI_mean",
    "LST_mean",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR"
]

for column in lag_columns:
    df[f"previous_{column}"] = (
        df.groupby("cell_id")[column].shift(1)
    )

# Same-season previous-year LST baseline
df["previous_year_same_season_LST"] = (
    df.groupby(["cell_id", "season"])["LST_mean"].shift(1)
)

# Encode the season being predicted
season_encoded = pd.get_dummies(
    df["season"],
    prefix="target_season",
    dtype=int
)

df = pd.concat([df, season_encoded], axis=1)


# ==========================================
# 4. DEFINE FEATURES AND TARGET
# ==========================================

feature_columns = [
    f"previous_{column}" for column in lag_columns
] + [
    "latitude",
    "longitude"
] + list(season_encoded.columns)

df = df.dropna(
    subset=feature_columns + [
        "LST_mean",
        "previous_year_same_season_LST"
    ]
).copy()


# ==========================================
# 5. HOLD OUT SPATIAL CELLS
# ==========================================

cells = df[["cell_id"]].drop_duplicates().reset_index(drop=True)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_cell_idx, test_cell_idx = next(
    splitter.split(cells, groups=cells["cell_id"])
)

train_cells = set(
    cells.iloc[train_cell_idx]["cell_id"]
)

test_cells = set(
    cells.iloc[test_cell_idx]["cell_id"]
)

# Training: earlier years + training locations
train_df = df[
    (df["year"] <= 2022)
    & (df["cell_id"].isin(train_cells))
].copy()

# Testing: later years + completely unseen locations
test_df = df[
    (df["year"] >= 2023)
    & (df["cell_id"].isin(test_cells))
].copy()

assert train_cells.isdisjoint(test_cells)
assert train_df["year"].max() <= 2022
assert test_df["year"].min() >= 2023

print("\n===== DATA SPLIT =====")
print("Training cells:", len(train_cells))
print("Testing cells:", len(test_cells))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Training years:", sorted(train_df["year"].unique()))
print("Testing years:", sorted(test_df["year"].unique()))


# ==========================================
# 6. TRAIN RANDOM FOREST
# ==========================================

X_train = train_df[feature_columns]
y_train = train_df["LST_mean"]

X_test = test_df[feature_columns]
y_test = test_df["LST_mean"]

model = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# ==========================================
# 7. EVALUATION
# ==========================================

def evaluate(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


rf_metrics = evaluate(y_test, predictions)

baseline_predictions = test_df[
    "previous_year_same_season_LST"
]

baseline_metrics = evaluate(
    y_test,
    baseline_predictions
)

print("\n===== COMBINED VALIDATION RESULTS =====")

print("\nRandom Forest:")
for metric, value in rf_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nSame-season Previous-Year Baseline:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# 8. PER-SEASON PERFORMANCE
# ==========================================

print("\n===== PERFORMANCE BY SEASON =====")

for season in season_order:

    season_data = test_df["season"] == season

    actual = y_test[season_data]
    predicted = predictions[season_data]

    if len(actual) == 0:
        continue

    metrics = evaluate(actual, predicted)

    print(f"\n{season}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


# ==========================================
# 9. SAVE PREDICTIONS
# ==========================================

results = test_df[
    [
        "cell_id",
        "latitude",
        "longitude",
        "year",
        "season",
        "LST_mean",
        "previous_year_same_season_LST"
    ]
].copy()

results["predicted_LST"] = predictions
results["prediction_error"] = (
    results["LST_mean"] - results["predicted_LST"]
)

results.to_csv(OUTPUT_FILE, index=False)

print("\nPredictions saved:", OUTPUT_FILE)
print("\nCombined validation completed.")
