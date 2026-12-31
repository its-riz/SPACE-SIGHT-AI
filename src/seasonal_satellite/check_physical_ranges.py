
import rasterio
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

RASTER_FOLDER = Path("data/raw/seasonal_satellite")

OUTPUT_FILE = Path(
    "reports/seasonal_physical_range_validation.csv"
)

# Initial quality-control limits
NDVI_MIN = -1
NDVI_MAX = 1

NDBI_MIN = -1
NDBI_MAX = 1

LST_MIN = -50
LST_MAX = 70


# ==========================================
# 2. VALIDATE EACH SEASONAL RASTER
# ==========================================

records = []

raster_files = sorted(
    RASTER_FOLDER.glob("*_features.tif")
)

print("Total raster files:", len(raster_files))


for path in raster_files:

    print("\n" + "=" * 65)
    print("Processing:", path.name)

    with rasterio.open(path) as src:

        ndvi = src.read(1).astype(np.float64)
        ndbi = src.read(2).astype(np.float64)
        lst = src.read(3).astype(np.float64)

    # --------------------------------------
    # Check finite values
    # --------------------------------------

    finite = (
        np.isfinite(ndvi)
        & np.isfinite(ndbi)
        & np.isfinite(lst)
    )

    # --------------------------------------
    # Identify physically invalid values
    # --------------------------------------

    invalid_ndvi = (
        finite
        & ((ndvi < NDVI_MIN) | (ndvi > NDVI_MAX))
    )

    invalid_ndbi = (
        finite
        & ((ndbi < NDBI_MIN) | (ndbi > NDBI_MAX))
    )

    invalid_lst = (
        finite
        & ((lst < LST_MIN) | (lst > LST_MAX))
    )

    # --------------------------------------
    # Check overlap between invalid indices
    # --------------------------------------

    invalid_both = invalid_ndvi & invalid_ndbi

    # Pixels valid across all three bands
    valid_all_three = (
        finite
        & ~invalid_ndvi
        & ~invalid_ndbi
        & ~invalid_lst
    )

    # --------------------------------------
    # Print results
    # --------------------------------------

    print("Total pixels:", ndvi.size)
    print("Finite pixels:", finite.sum())

    print("\nInvalid NDVI pixels:", invalid_ndvi.sum())
    print("Invalid NDBI pixels:", invalid_ndbi.sum())
    print("Invalid LST pixels:", invalid_lst.sum())

    print("\nInvalid NDVI and NDBI overlap:", invalid_both.sum())

    print(
        "Pixels valid across all bands:",
        valid_all_three.sum()
    )

    # --------------------------------------
    # Save results
    # --------------------------------------

    records.append({

        "file": path.name,

        "total_pixels": ndvi.size,

        "finite_pixels": int(finite.sum()),

        "invalid_NDVI": int(invalid_ndvi.sum()),

        "invalid_NDBI": int(invalid_ndbi.sum()),

        "invalid_LST": int(invalid_lst.sum()),

        "NDVI_NDBI_overlap": int(invalid_both.sum()),

        "valid_all_three": int(valid_all_three.sum()),

        "valid_percentage": round(
            valid_all_three.sum() / ndvi.size * 100,
            3
        )

    })


# ==========================================
# 3. CREATE VALIDATION REPORT
# ==========================================

df = pd.DataFrame(records)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)


# ==========================================
# 4. OVERALL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("OVERALL PHYSICAL RANGE VALIDATION")
print("=" * 65)

print("Files inspected:", len(df))

print(
    "Total invalid NDVI pixels:",
    df["invalid_NDVI"].sum()
)

print(
    "Total invalid NDBI pixels:",
    df["invalid_NDBI"].sum()
)

print(
    "Total invalid LST pixels:",
    df["invalid_LST"].sum()
)

print(
    "Total NDVI-NDBI overlap:",
    df["NDVI_NDBI_overlap"].sum()
)

print(
    "Lowest valid pixel coverage:",
    df["valid_percentage"].min(),
    "%"
)

print("\nLowest coverage rasters:")

print(
    df.nsmallest(10, "valid_percentage")[
        [
            "file",
            "invalid_NDVI",
            "invalid_NDBI",
            "invalid_LST",
            "NDVI_NDBI_overlap",
            "valid_all_three",
            "valid_percentage"
        ]
    ].to_string(index=False)
)

print("\nValidation report saved to:", OUTPUT_FILE)
