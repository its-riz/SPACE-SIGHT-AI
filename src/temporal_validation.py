
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
df = pd.read_csv("reports/spatial_ml_dataset.csv")

features = [
    "NDVI_mean",
    "NDBI_mean",
    "T2M",
    "RH2M",
    "PRECTOTCORR"
]

target = "LST_mean"

# Temporal split
train = df[df["year"] <= 2023]
test = df[df["year"] >= 2024]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("Training years:", train["year"].min(), "-", train["year"].max())
print("Testing years:", sorted(test["year"].unique()))

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)
# Predictions
train_predictions = model.predict(X_train)
predictions = model.predict(X_test)

# Training metrics
train_mae = mean_absolute_error(y_train, train_predictions)
train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
train_r2 = r2_score(y_train, train_predictions)

# Testing metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== TRAINING PERFORMANCE =====")
print(f"Training MAE: {train_mae:.4f} °C")
print(f"Training RMSE: {train_rmse:.4f} °C")
print(f"Training R²: {train_r2:.4f}")

print("\n===== TESTING PERFORMANCE =====")
print(f"Testing MAE: {mae:.4f} °C")
print(f"Testing RMSE: {rmse:.4f} °C")
print(f"Testing R²: {r2:.4f}")
# Evaluate
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== TEMPORAL VALIDATION RESULTS =====")
print(f"Training observations: {len(X_train)}")
print(f"Testing observations: {len(X_test)}")
print(f"MAE: {mae:.4f} °C")
print(f"RMSE: {rmse:.4f} °C")
print(f"R² Score: {r2:.4f}")

# Save results
results = test[["year", "grid_id", "latitude", "longitude"]].copy()
results["Actual_LST"] = y_test.values
results["Predicted_LST"] = predictions

results.to_csv(
    "reports/temporal_validation_predictions.csv",
    index=False
)

print("\nTemporal predictions saved!")
