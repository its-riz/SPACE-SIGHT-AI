
import rasterio
import numpy as np
import pandas as pd

from pathlib import Path
from rasterio.transform import xy

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

RASTER_FOLDER = Path("data/processed")
WEATHER_FILE = Path("reports/ml_dataset.csv")
OUTPUT_FILE = Path("reports/spatial_ml_dataset.csv")

CELL_SIZE = 10
MIN_VALID_PIXELS = 80

# ==========================================
# 2. LOAD WEATHER DATA
# ==========================================

weather = pd.read_csv(WEATHER_FILE)

weather = weather.set_index("year")

print("Weather data loaded successfully.")

# ==========================================
# 3. FIND SATELLITE RASTERS
# ==========================================

raster_files = sorted(RASTER_FOLDER.glob("*_features.tif"))

all_observations = []

reference = None

print("\nTotal raster files:", len(raster_files))

# ==========================================
# 4. PROCESS EACH YEAR
# ==========================================

for file in raster_files:

    year = int(file.stem.split("_")[-2])

    print(f"\nProcessing year: {year}")

    with rasterio.open(file) as src:

        # Check geographical alignment
        if reference is None:

            reference = (
                src.width,
                src.height,
                src.crs,
                src.transform
            )

        else:

            current = (
                src.width,
                src.height,
                src.crs,
                src.transform
            )

            if current != reference:
                raise ValueError(
                    f"Raster alignment mismatch: {file.name}"
                )

        # Read the three satellite bands
        ndvi = src.read(1, masked=True).filled(np.nan)
        ndbi = src.read(2, masked=True).filled(np.nan)
        lst = src.read(3, masked=True).filled(np.nan)

        # Keep only pixels valid in all three bands
        valid = (
            np.isfinite(ndvi)
            & np.isfinite(ndbi)
            & np.isfinite(lst)
        )

        height, width = ndvi.shape

        rows = height // CELL_SIZE
        cols = width // CELL_SIZE

        # Ignore incomplete edge blocks
        usable_height = rows * CELL_SIZE
        usable_width = cols * CELL_SIZE

        ndvi = ndvi[:usable_height, :usable_width]
        ndbi = ndbi[:usable_height, :usable_width]
        lst = lst[:usable_height, :usable_width]

        valid = valid[:usable_height, :usable_width]

        cell_count = 0

        # ==================================
        # 5. EXTRACT SPATIAL GRID CELLS
        # ==================================

        for r in range(rows):

            for c in range(cols):

                r_start = r * CELL_SIZE
                c_start = c * CELL_SIZE

                r_end = r_start + CELL_SIZE
                c_end = c_start + CELL_SIZE

                # Extract one 10x10 cell
                cell_valid = valid[
                    r_start:r_end,
                    c_start:c_end
                ]

                valid_count = int(cell_valid.sum())

                if valid_count < MIN_VALID_PIXELS:
                    continue

                cell_ndvi = ndvi[
                    r_start:r_end,
                    c_start:c_end
                ][cell_valid]

                cell_ndbi = ndbi[
                    r_start:r_end,
                    c_start:c_end
                ][cell_valid]

                cell_lst = lst[
                    r_start:r_end,
                    c_start:c_end
                ][cell_valid]

                # Get geographical cell centre
                longitude, latitude = xy(
                    src.transform,
                    r_start + CELL_SIZE // 2,
                    c_start + CELL_SIZE // 2,
                    offset="center"
                )

                # Attach annual weather measurements
                if year not in weather.index:
                    raise ValueError(
                        f"Weather data missing for {year}"
                    )

                observation = {
                    "year": year,
                    "grid_id": f"r{r:03d}_c{c:03d}",
                    "latitude": latitude,
                    "longitude": longitude,

                    "NDVI_mean": np.mean(cell_ndvi),
                    "NDBI_mean": np.mean(cell_ndbi),
                    "LST_mean": np.mean(cell_lst),

                    "T2M": weather.loc[year, "T2M"],
                    "RH2M": weather.loc[year, "RH2M"],
                    "PRECTOTCORR": weather.loc[
                        year, "PRECTOTCORR"
                    ],

                    "valid_pixels": valid_count
                }

                all_observations.append(observation)

                cell_count += 1

        print("Spatial cells extracted:", cell_count)

# ==========================================
# 6. CREATE FINAL DATASET
# ==========================================

df = pd.DataFrame(all_observations)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== SPATIAL DATASET RESULTS ==========")

print("Dataset shape:", df.shape)

print("\nFirst five observations:")
print(df.head())

print("\nObservations per year:")
print(df.groupby("year").size())

print("\nMissing values:")
print(df.isnull().sum())

print("\nSaved successfully:")
print(OUTPUT_FILE)
