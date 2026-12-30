import requests
import pandas as pd
import json
from pathlib import Path

# Project location
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Approximate Chandigarh city-centre point
latitude = 30.7333
longitude = 76.7794

url = "https://power.larc.nasa.gov/api/temporal/daily/point"

params = {
    "parameters": "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M",
    "community": "RE",
    "longitude": longitude,
    "latitude": latitude,
    "start": "20150101",
    "end": "20251231",
    "format": "JSON",
    "time-standard": "UTC"
}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

data = response.json()

# Preserve the original response
with open(RAW_DIR / "nasa_power_raw.json", "w") as file:
    json.dump(data, file, indent=4)

# Extract parameter values
parameters = data["properties"]["parameter"]

df = pd.DataFrame(parameters)

df.index.name = "date"
df = df.reset_index()

# Convert YYYYMMDD into a proper date
df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")

# Save a CSV copy
df.to_csv(RAW_DIR / "nasa_power_daily.csv", index=False)

print("NASA POWER data downloaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())
print("Saved in:", RAW_DIR)