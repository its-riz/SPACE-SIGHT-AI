
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load spatial dataset
df = pd.read_csv("reports/spatial_ml_dataset.csv")

# 2. Select input features and target
features = [
    "NDVI_mean",
    "NDBI_mean",
    "T2M",
    "RH2M",
    "PRECTOTCORR"
]

target = "LST_mean"

X = df[features]
y = df[target]

# 3. Split by spatial grid to reduce spatial leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["grid_id"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# 4. Build Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== SPACE SIGHT AI: RANDOM FOREST RESULTS =====")

print(f"Training observations: {len(X_train)}")
print(f"Testing observations: {len(X_test)}")

print(f"\nMAE: {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")
print(f"R² Score: {r2:.4f}")

# 8. Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))

# 9. Save predictions
results = pd.DataFrame({
    "Actual_LST": y_test,
    "Predicted_LST": predictions
})

results.to_csv(
    "reports/random_forest_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")
