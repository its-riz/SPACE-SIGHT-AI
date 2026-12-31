
import ee
import rasterio
from pathlib import Path

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

PROJECT_ID = "space-sight-ai"
# Initialise Earth Engine
ee.Initialize(project=PROJECT_ID)

ROI = ee.Geometry.Rectangle([
    76.70, 30.65,
    76.90, 30.82
])

DRIVE_FOLDER = "SPACE_SIGHT_AI_Seasonal_Landsat"


# ==========================================
# 2. MATCH EXISTING RASTER GRID
# ==========================================


# ==========================================
# 2. MATCH EXISTING RASTER GRID
# ==========================================

raster_files = sorted(
    Path("data/processed").glob("*_features.tif")
)

if not raster_files:
    raise FileNotFoundError(
        "No existing processed annual TIFFs found."
    )

with rasterio.open(raster_files[0]) as src:

    reference_transform = src.transform
    reference_crs = src.crs.to_string()

    reference_bounds = src.bounds

    reference_width = src.width
    reference_height = src.height

EXPORT_TRANSFORM = [
    reference_transform.a,
    reference_transform.b,
    reference_transform.c,
    reference_transform.d,
    reference_transform.e,
    reference_transform.f
]

# Use the exact bounds of the existing raster
EXPORT_REGION = ee.Geometry.Rectangle(
    [
        reference_bounds.left,
        reference_bounds.bottom,
        reference_bounds.right,
        reference_bounds.top
    ],
    proj=ee.Projection(reference_crs),
    geodesic=False
)

print("Reference raster:", raster_files[0])
print("CRS:", reference_crs)
print("Dimensions:", reference_width, reference_height)
print("Bounds:", reference_bounds)
print("Transform:", EXPORT_TRANSFORM)

# ==========================================
# 3. CLOUD AND SHADOW MASKING
# ==========================================

def mask_clouds(image):

    qa = image.select("QA_PIXEL")

    # Mask fill, dilated cloud, cirrus,
    # cloud, cloud shadow and snow.
    cloud_mask = qa.bitwiseAnd(63).eq(0)

    # Remove saturated pixels
    saturation_mask = image.select(
        "QA_RADSAT"
    ).eq(0)

    return image.updateMask(
        cloud_mask.And(saturation_mask)
    )


# ==========================================
# 4. PREPARE SATELLITE FEATURES
# ==========================================

def prepare_image(image):

    image = mask_clouds(image)

    # Surface reflectance scaling
    red = (
        image.select("SR_B4")
        .multiply(0.0000275)
        .add(-0.2)
    )

    nir = (
        image.select("SR_B5")
        .multiply(0.0000275)
        .add(-0.2)
    )

    swir = (
        image.select("SR_B6")
        .multiply(0.0000275)
        .add(-0.2)
    )

    # NDVI
    ndvi = image.expression(
        "(nir - red) / (nir + red)",
        {
            "nir": nir,
            "red": red
        }
    ).rename("NDVI").updateMask(
        nir.add(red).neq(0)
    )

    # NDBI
    ndbi = image.expression(
        "(swir - nir) / (swir + nir)",
        {
            "swir": swir,
            "nir": nir
        }
    ).rename("NDBI").updateMask(
        swir.add(nir).neq(0)
    )

    # Land Surface Temperature in Celsius
    lst = (
        image.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
        .rename("LST_C")
    )

    return (
        ee.Image.cat([ndvi, ndbi, lst])
        .copyProperties(
            image,
            ["system:time_start"]
        )
    )


# ==========================================
# 5. LOAD LANDSAT 8 AND LANDSAT 9
# ==========================================

landsat8 = ee.ImageCollection(
    "LANDSAT/LC08/C02/T1_L2"
)

landsat9 = ee.ImageCollection(
    "LANDSAT/LC09/C02/T1_L2"
)

# ==========================================
# 6. DEFINE SEASONS
# ==========================================

SEASONS = {
    "Winter": ("01-01", "03-01"),

    "Pre-monsoon": ("03-01", "06-01"),

    "Monsoon": ("06-01", "10-01"),

    "Post-monsoon": ("10-01", "01-01")
}

# ==========================================
# 7. CREATE SEASONAL COMPOSITES
# ==========================================

for year in range(2015, 2026):
    for season, dates in SEASONS.items():

        

        start_month, end_month = dates
        start_date = f"{year}-{start_month}"

        if season == "Post-monsoon":
            end_date = f"{year + 1}-{end_month}"
        else:
            end_date = f"{year}-{end_month}"

        # Keep the rest of your existing export code unchanged

        print(f"\nProcessing {season}")

        collection = (
            landsat8.merge(landsat9)
            .filterBounds(ROI)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUD_COVER", 70))
            .map(prepare_image)
        )

        image_count = collection.size().getInfo()

        print("Available images:", image_count)

        if image_count == 0:
            print("No images found. Skipping.")
            continue

        composite = (
            collection
            .median()
            .clip(ROI)
            .select(["NDVI", "NDBI", "LST_C"])
        )

        safe_season = season.replace("-", "_")
        filename = f"chandigarh_{year}_{safe_season}_features"

        task = ee.batch.Export.image.toDrive(
            image=composite,
            description=f"SPACE_SIGHT_{year}_{safe_season}",
            folder=DRIVE_FOLDER,
            fileNamePrefix=filename,
            region=EXPORT_REGION,
            crs=reference_crs,
            crsTransform=EXPORT_TRANSFORM,
            maxPixels=1e13
        )

        task.start()
        print("Export started:", filename)

print("\nPilot seasonal export task submitted!")
