import ee

# Your Google Cloud Project ID
PROJECT_ID = "space-sight-ai"

# Connect to Earth Engine
ee.Initialize(project=PROJECT_ID)

print("Earth Engine connected successfully!")

# Test access to Landsat 8
landsat = ee.ImageCollection(
    "LANDSAT/LC08/C02/T1_L2"
)

# Filter images for Chandigarh during 2020
images = (
    landsat
    .filterBounds(
        ee.Geometry.Point([76.7794, 30.7333])
    )
    .filterDate("2020-01-01", "2021-01-01")
)

print("Available Landsat images:", images.size().getInfo())