
import rasterio
import numpy as np
import pandas as pd

from pathlib import Path
from rasterio.transform import xy


# =====================================================
# 1. PROJECT SETTINGS
# =====================================================

RASTER_FOLDER = Path("data/raw/seasonal_satellite")

WEATHER_FILE = Path(
    "data/processed/seasonal_weather_2015_2025.csv"
)

OUTPUT_FILE = Path(
    "reports/seasonal_spatial_ml_dataset.csv"
)

CELL_SIZE = 10
MIN_VALID_PIXELS = 80

BAND_NAMES = ["NDVI", "NDBI", "LST_C"]


# =====================================================
# 2. LOAD SEASONAL WEATHER DATA
# =====================================================

print("Loading seasonal weather data...")

weather = pd.read_csv(WEATHER_FILE)

required_weather_columns = [
    "year",
    "season",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "RH2M",
    "PRECTOTCORR",
    "observed_days"
]

missing_columns = [
    col for col in required_weather_columns
    if col not in weather.columns
]

if missing_columns:
    raise ValueError(
        f"Missing weather columns: {missing_columns}"
    )

weather["year"] = weather["year"].astype(int)
weather["season"] = weather["season"].str.strip()

weather_lookup = weather.set_index(
    ["year", "season"]
).to_dict("index")

print("Weather records:", len(weather))


# =====================================================
# 3. PROCESS SEASONAL SATELLITE RASTERS
# =====================================================

records = []

raster_files = sorted(
    RASTER_FOLDER.glob("*_features.tif")
)

print("\nTotal seasonal rasters:", len(raster_files))


for raster_path in raster_files:

    print("\nProcessing:", raster_path.name)

    # Extract year and season from filename
    filename_parts = raster_path.stem.split("_")

    year = int(filename_parts[1])

    season = "_".join(filename_parts[2:-1]).replace("_", "-")

    # Correct the multiword season name
    if season == "Pre-monsoon":
        season = "Pre-monsoon"
    elif season == "Post-monsoon":
        season = "Post-monsoon"

    # Load corresponding weather
    weather_key = (year, season)

    if weather_key not in weather_lookup:
        raise ValueError(
            f"Weather data missing for {year}, {season}"
        )

    weather_values = weather_lookup[weather_key]

    # -------------------------------------------------
    # Read raster
    # -------------------------------------------------

    with rasterio.open(raster_path) as src:

        ndvi = src.read(1).astype(np.float64)
        ndbi = src.read(2).astype(np.float64)
        lst = src.read(3).astype(np.float64)

        transform = src.transform
        crs = src.crs

        height = src.height
        width = src.width

    # -------------------------------------------------
    # Apply common pixel-quality mask
    # -------------------------------------------------

    valid_mask = (
        np.isfinite(ndvi)
        & np.isfinite(ndbi)
        & np.isfinite(lst)
        & (ndvi >= -1)
        & (ndvi <= 1)
        & (ndbi >= -1)
        & (ndbi <= 1)
        & (lst >= -50)
        & (lst <= 70)
    )

    # -------------------------------------------------
    # Divide raster into spatial cells
    # -------------------------------------------------

    rows_generated = 0

    for row_start in range(0, height, CELL_SIZE):

        for col_start in range(0, width, CELL_SIZE):

            row_end = min(
                row_start + CELL_SIZE,
                height
            )

            col_end = min(
                col_start + CELL_SIZE,
                width
            )

            cell_mask = valid_mask[
                row_start:row_end,
                col_start:col_end
            ]

            valid_count = int(cell_mask.sum())

            # Skip cells with insufficient observations
            if valid_count < MIN_VALID_PIXELS:
                continue

            cell_ndvi = ndvi[
                row_start:row_end,
                col_start:col_end
            ][cell_mask]

            cell_ndbi = ndbi[
                row_start:row_end,
                col_start:col_end
            ][cell_mask]

            cell_lst = lst[
                row_start:row_end,
                col_start:col_end
            ][cell_mask]

            # Cell centre coordinates
            centre_row = (row_start + row_end - 1) // 2
            centre_col = (col_start + col_end - 1) // 2

            longitude, latitude = xy(
                transform,
                centre_row,
                centre_col,
                offset="center"
            )

            cell_id = (
                f"R{row_start // CELL_SIZE:03d}_"
                f"C{col_start // CELL_SIZE:03d}"
            )

            records.append({

                "cell_id": cell_id,

                "latitude": latitude,
                "longitude": longitude,

                "year": year,
                "season": season,

                "NDVI_mean": float(np.mean(cell_ndvi)),
                "NDVI_median": float(np.median(cell_ndvi)),

                "NDBI_mean": float(np.mean(cell_ndbi)),
                "NDBI_median": float(np.median(cell_ndbi)),

                "LST_mean": float(np.mean(cell_lst)),
                "LST_median": float(np.median(cell_lst)),

                "valid_pixels": valid_count,

                "T2M": weather_values["T2M"],
                "T2M_MAX": weather_values["T2M_MAX"],
                "T2M_MIN": weather_values["T2M_MIN"],
                "RH2M": weather_values["RH2M"],
                "PRECTOTCORR": weather_values["PRECTOTCORR"],
                "observed_days": weather_values["observed_days"]

            })

            rows_generated += 1

    print("Spatial cells generated:", rows_generated)


# =====================================================
# 4. CREATE FINAL DATASET
# =====================================================

print("\nCreating final dataset...")

df = pd.DataFrame(records)

if df.empty:
    raise ValueError(
        "No spatial records generated. Check raster and weather data."
    )

# Sort records
df = df.sort_values(
    ["year", "season", "cell_id"]
).reset_index(drop=True)

# Check duplicate spatial observations
duplicates = df.duplicated(
    subset=["year", "season", "cell_id"]
).sum()

if duplicates:
    raise ValueError(
        f"Found {duplicates} duplicate spatial observations."
    )

# Save
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)


# =====================================================
# 5. DATASET SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("SEASONAL SPATIAL DATASET SUMMARY")
print("=" * 60)

print("Dataset shape:", df.shape)

print("Unique spatial cells:", df["cell_id"].nunique())

print("Years:", sorted(df["year"].unique()))

print("\nSeasonal records:")
print(
    df.groupby(["year", "season"]).size().to_string()
)

print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\nDuplicate records:", duplicates)

print("\nValid pixel statistics:")
print(df["valid_pixels"].describe())

print("\nSaved dataset:", OUTPUT_FILE)
