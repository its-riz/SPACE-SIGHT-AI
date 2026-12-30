import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "nasa_power_daily.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(RAW_FILE)

print("Original shape:", df.shape)

# Convert date column
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

# Convert measurements to numeric
for column in df.columns:

    if column != "date":

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# NASA POWER missing-value indicator
df = df.replace(-999, float("nan"))

# Remove invalid dates
df = df.dropna(subset=["date"])

# Remove duplicate dates
df = df.drop_duplicates(subset=["date"])

# Sort chronologically
df = df.sort_values("date")

# Remove rows where all measurements are missing
measurement_columns = [
    col for col in df.columns if col != "date"
]

df = df.dropna(
    subset=measurement_columns,
    how="all"
)

# Save cleaned data
output_file = OUTPUT_DIR / "nasa_power_cleaned.csv"

df.to_csv(output_file, index=False)

print("\nCleaning completed!")

print("Final shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset preview:")
print(df.head())

print("\nSaved to:", output_file)