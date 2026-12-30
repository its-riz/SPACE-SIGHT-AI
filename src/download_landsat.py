import ee

# Replace this with your actual Google Cloud Project ID
PROJECT_ID = "space-sight-ai"

# Connect to Earth Engine
ee.Initialize(project=PROJECT_ID)

# Approximate study-area rectangle around Chandigarh.
# This is a pilot boundary, not the official city boundary.
roi = ee.Geometry.Rectangle([
    76.70, 30.65,
    76.90, 30.82
])

def mask_clouds(image):
    qa = image.select("QA_PIXEL")

    # Mask fill, dilated cloud, cirrus, cloud,
    # cloud shadow and snow pixels.
    mask = qa.bitwiseAnd(63).eq(0)

    return image.updateMask(mask)


def prepare_image(image):
    image = mask_clouds(image)

    # Convert surface reflectance to reflectance values
    red = image.select("SR_B4").multiply(0.0000275).add(-0.2)
    nir = image.select("SR_B5").multiply(0.0000275).add(-0.2)
    swir = image.select("SR_B6").multiply(0.0000275).add(-0.2)

    # Convert surface temperature to Celsius
    lst = (
        image.select("ST_B10")
        .multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
    )

    return (
        ee.Image.cat([red, nir, swir, lst])
        .rename(["red", "nir", "swir1", "lst_c"])
        .copyProperties(image, ["system:time_start"])
    )


for year in range(2015, 2026):

    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(roi)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUD_COVER", 70))
        .map(prepare_image)
    )

    image_count = collection.size().getInfo()

    print(f"{year}: {image_count} available images")

    if image_count == 0:
        print("No images found. Skipping year.")
        continue

    composite = collection.median().clip(roi)

    task = ee.batch.Export.image.toDrive(
        image=composite,
        description=f"SPACE_SIGHT_AI_{year}",
        folder="SPACE_SIGHT_AI_Landsat",
        fileNamePrefix=f"chandigarh_landsat_{year}",
        region=roi,
        scale=30,
        maxPixels=1e13
    )

    task.start()

    print(f"Export started for {year}")