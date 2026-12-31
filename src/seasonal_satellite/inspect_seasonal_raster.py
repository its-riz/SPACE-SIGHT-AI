
import rasterio
import csv
import re
from pathlib import Path

# ==========================================
# 1. SETTINGS
# ==========================================

FOLDER = Path("data/raw/seasonal_satellite")

REFERENCE_FILE = Path(
    "data/processed/chandigarh_landsat_2015_features.tif"
)

REPORT_FILE = Path(
    "reports/seasonal_raster_validation.csv"
)

SEASONS = [
    "Winter",
    "Pre_monsoon",
    "Monsoon",
    "Post_monsoon"
]

BANDS = ["NDVI", "NDBI", "LST_C"]

EXPECTED_FILES = {
    f"chandigarh_{year}_{season}_features.tif"
    for year in range(2015, 2026)
    for season in SEASONS
}

# ==========================================
# 2. LOAD REFERENCE RASTER
# ==========================================

with rasterio.open(REFERENCE_FILE) as ref:

    ref_width = ref.width
    ref_height = ref.height
    ref_crs = ref.crs
    ref_transform = ref.transform
    ref_bounds = ref.bounds

print("REFERENCE RASTER LOADED")
print("Dimensions:", ref_width, ref_height)
print("CRS:", ref_crs)

# ==========================================
# 3. FIND SEASONAL FILES
# ==========================================

files = sorted(FOLDER.glob("*_features.tif"))

print("\nTotal TIFF files found:", len(files))
print("Expected TIFF files:", len(EXPECTED_FILES))

found_names = {f.name for f in files}

missing_files = sorted(EXPECTED_FILES - found_names)
unexpected_files = sorted(found_names - EXPECTED_FILES)

print("\nMissing files:", len(missing_files))

for name in missing_files:
    print("MISSING:", name)

if unexpected_files:
    print("\nUnexpected files:")

    for name in unexpected_files:
        print(name)

# ==========================================
# 4. VALIDATE EACH RASTER
# ==========================================

results = []

for path in files:

    print("\n" + "=" * 65)
    print("FILE:", path.name)
    print("=" * 65)

    match = re.match(
        r"chandigarh_(\d{4})_(Winter|Pre_monsoon|Monsoon|Post_monsoon)_features\.tif$",
        path.name
    )

    if not match:
        print("WARNING: Unexpected filename format")
        continue

    year = int(match.group(1))
    season = match.group(2)

    with rasterio.open(path) as src:

        dimensions_ok = (
            src.width == ref_width
            and src.height == ref_height
        )

        crs_ok = src.crs == ref_crs

        transform_ok = all(
            abs(a - b) < 1e-10
            for a, b in zip(src.transform, ref_transform)
        )

        bounds_ok = all(
            abs(a - b) < 1e-9
            for a, b in zip(src.bounds, ref_bounds)
        )

        bands_ok = src.count == 3

        print("Dimensions:", src.width, src.height)
        print("Bands:", src.count)
        print("CRS:", src.crs)
        print("Dimensions match:", dimensions_ok)
        print("CRS match:", crs_ok)
        print("Transform match:", transform_ok)
        print("Bounds match:", bounds_ok)
        print("Three bands:", bands_ok)

        row = {
            "year": year,
            "season": season,
            "filename": path.name,
            "dimensions_ok": dimensions_ok,
            "crs_ok": crs_ok,
            "transform_ok": transform_ok,
            "bounds_ok": bounds_ok,
            "bands_ok": bands_ok
        }

        for i, band_name in enumerate(BANDS, start=1):

            if i > src.count:
                continue

            data = src.read(i, masked=True)

            valid = int(data.count())
            total = data.size
            missing = total - valid

            coverage = (
                valid / total * 100
                if total else 0
            )

            print(f"\n{band_name}")
            print("Valid pixels:", valid)
            print("Missing pixels:", missing)
            print("Coverage:", round(coverage, 2), "%")

            if valid > 0:

                minimum = float(data.min())
                maximum = float(data.max())
                mean = float(data.mean())

                print("Minimum:", minimum)
                print("Maximum:", maximum)
                print("Mean:", mean)

            else:
                minimum = maximum = mean = None

            row[f"{band_name}_valid"] = valid
            row[f"{band_name}_missing"] = missing
            row[f"{band_name}_coverage"] = round(
                coverage, 2
            )
            row[f"{band_name}_min"] = minimum
            row[f"{band_name}_max"] = maximum
            row[f"{band_name}_mean"] = mean

        results.append(row)

# ==========================================
# 5. SAVE VALIDATION REPORT
# ==========================================

if results:

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(results[0].keys())

    with open(
        REPORT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("FINAL VALIDATION SUMMARY")
print("=" * 65)

print("Files found:", len(files))
print("Files inspected:", len(results))
print("Expected files:", len(EXPECTED_FILES))
print("Missing files:", len(missing_files))

structural_passes = sum(
    all(row.get(key, False) for key in [
        "dimensions_ok",
        "crs_ok",
        "transform_ok",
        "bounds_ok",
        "bands_ok"
    ])
    for row in results
)

print("Structurally valid rasters:", structural_passes)
print("Structurally problematic rasters:", len(results) - structural_passes)

print("\nValidation report saved:", REPORT_FILE)
