
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "reports" / "seasonal_spatial_ml_dataset.csv"

df = pd.read_csv(FILE)

columns = [
    "LST_mean",
    "NDVI_mean",
    "NDBI_mean",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR"
]

print("\n===== SEASONAL VALUES BY YEAR =====")

summary = (
    df.groupby(["year", "season"])[columns]
    .mean()
    .round(3)
)

print(summary.to_string())

print("\n===== PRE-MONSOON LST DISTRIBUTION =====")

premonsoon = df[df["season"] == "Pre-monsoon"]

print(
    premonsoon.groupby("year")["LST_mean"]
    .agg(["mean", "median", "std", "min", "max"])
    .round(3)
)

print("\n===== 2024 PRE-MONSOON VS OTHER YEARS =====")

comparison = (
    df[df["season"] == "Pre-monsoon"]
    .groupby("year")[columns]
    .mean()
    .round(3)
)

print(comparison.to_string())
