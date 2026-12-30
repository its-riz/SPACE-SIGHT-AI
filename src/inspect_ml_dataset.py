
import pandas as pd

# Load dataset
df = pd.read_csv("reports/ml_dataset.csv")

print("\n========== DATASET OVERVIEW ==========")

print("\nShape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\n========== TARGET VARIABLE ==========")

print(df["LST_mean"].describe())
