"""
Raster I/O and display helpers (GeoTIFF, PNG overlays, GeoJSON).
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS as RioCRS
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from shapely.geometry import shape

from eo_agent.schemas import BBox

# A coordinate reference system (CRS) says how positions in an image map to places on Earth.
# EPSG:3857 (Web Mercator) is the flat map projection used by web maps like Leaflet, OpenStreetMap or Google Maps.
# EPSG:4326 (WGS84) is plain latitude/longitude, the same coordinates a GPS shows.
WEB_MERCATOR = RioCRS.from_epsg(3857)
WGS84 = RioCRS.from_epsg(4326)


# Save an image array as a GeoTIFF: a normal TIFF image plus information about where on Earth it lies.
# data has the shape (bands, height, width). A band is one layer of the image, e.g. the red channel or a mask.
def write_geotiff(path: Path, data: np.ndarray, transform: Affine, crs, nodata: float | None = None, band_names: list[str] | None = None) -> Path:
    # A single 2D layer gets an extra band axis in front, so the code below always sees (bands, height, width)
    if data.ndim == 2:
        data = data[None]

    path.parent.mkdir(parents=True, exist_ok=True)

    # The profile describes the file: size, number of bands, data type and where it lies on Earth.
    # crs is the coordinate system. transform says where the top-left pixel lies and how large one pixel is on the ground.
    # nodata is the value that marks "no measurement here".
    # The file is compressed and stored in 256x256 tiles, so single parts of it can be read quickly.
    profile = {"driver": "GTiff",
               "height": data.shape[1],
               "width": data.shape[2],
               "count": data.shape[0],
               "dtype": data.dtype,
               "crs": crs,
               "transform": transform,
               "nodata": nodata,
               "compress": "deflate",
               "tiled": True,
               "blockxsize": 256,
               "blockysize": 256}

    # A predictor stores the differences between neighbouring pixels instead of the raw values, which compresses much better.
    # 3 is meant for floating point numbers, 2 for integers. Single-byte data (e.g. masks) compresses well without it.
    if data.dtype.kind == "f":
        profile["predictor"] = 3
    elif data.dtype.itemsize > 1:
        profile["predictor"] = 2
    
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(data)
        # Store band names such as "B04", so read_geotiff can give them back later
        if band_names:
            dataset.descriptions = tuple(band_names)
    
    return path


# Load a GeoTIFF and return the pixel values, the transform (where the pixels lie), the CRS and the band names.
# Bands without a name are called band1, band2, ...
def read_geotiff(path: Path) -> tuple[np.ndarray, Affine, RioCRS, list[str]]:
    with rasterio.open(path) as dataset:
        names = [name or f"band{i + 1}" for i, name in enumerate(dataset.descriptions)]
        return dataset.read(), dataset.transform, dataset.crs, names


# Find the bounding box (west, south, east, north) of an image in latitude/longitude
def wgs84_bounds(shape_hw: tuple[int, int], transform: Affine, crs) -> BBox:

    # The transform turns pixel positions (column, row) into map coordinates.
    # (0, 0) is the top-left corner of the image and (width, height) is the bottom-right corner.
    height, width = shape_hw
    left, top = transform @ (0, 0)
    right, bottom = transform @ (width, height)

    # Convert the box into latitude/longitude.
    # densify_pts adds extra points along each edge, because a straight edge in one coordinate system can become curved in another.
    west, south, east, north = transform_bounds(crs, WGS84, min(left, right), min(top, bottom), max(left, right), max(top, bottom), densify_pts=21)
    return BBox(west=west, south=south, east=east, north=north)


def true_color(stack: np.ndarray, band_names: list[str], valid: np.ndarray | None = None) -> np.ndarray:
    """Percentile-stretched uint8 RGB image (H, W, 3) from B04/B03/B02."""
    # Sentinel-2 records light in many bands. B04 is red, B03 is green and B02 is blue.
    # Stacking these three gives an image that looks like a normal photo.
    rgb = np.stack([stack[band_names.index(name)] for name in ("B04", "B03", "B02")], axis=-1).astype(np.float32)

    # Pixels without data (NaN or all bands zero) are ignored
    if valid is None:
        valid = np.all(np.isfinite(rgb), axis=-1) & (rgb.sum(axis=-1) > 0)
    if not valid.any():
        return np.zeros(rgb.shape, dtype=np.uint8)

    # The raw values are reflectance numbers, not 0-255 colours. Most of them sit in a narrow range, so the image would look dark.
    # Stretch the range between the 2nd and 98th percentile to 0..1.
    # The darkest and brightest 2 % are clipped, so a few very bright clouds do not make the rest of the image look grey.
    low, high = np.percentile(rgb[valid], [2, 98])
    scaled = np.clip((rgb - low) / max(high - low, 1e-6), 0, 1)

    # Convert to 0-255 colour values and paint pixels without data black
    image = (scaled * 255).astype(np.uint8)
    image[~valid] = 0
    return image


# Turn a mask of class numbers (e.g. 0 = land, 1 = water) into a coloured image.
# colors maps each class number to (red, green, blue, alpha). Alpha is the transparency (0 = invisible, 255 = solid).
def mask_to_rgba(mask: np.ndarray, colors: dict[int, tuple[int, int, int, int]]) -> np.ndarray:
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    for value, color in colors.items():
        rgba[mask == value] = color
    return rgba


def save_display_png(image: np.ndarray, transform: Affine, crs, path: Path, categorical: bool = False, max_side: int | None = None) -> BBox:
    """
    Warp an (H, W, C) uint8 image to Web Mercator and save it as PNG for a Leaflet ImageOverlay.

    Leaflet stretches overlays linearly in Web Mercator, so the image must be on that grid to line up exactly.
    Returns the WGS84 bounds to pass to folium. max_side downsamples the image first, used for the light map overlays.
    """
    height, width, channels = image.shape

    # Large images are shrunk first, so the map stays fast.
    # Masks (categorical) use nearest neighbour, which copies the closest pixel, so class numbers are never mixed.
    # Photos use bilinear, which blends neighbouring pixels for a smoother look.
    # The transform is scaled too, because each pixel now covers a larger piece of ground.
    if max_side and max(height, width) > max_side:
        scale = max(height, width) / max_side
        new_width, new_height = round(width / scale), round(height / scale)
        
        image = np.asarray(Image.fromarray(np.ascontiguousarray(image)).resize((new_width, new_height), Image.NEAREST if categorical else Image.BILINEAR))
        transform = transform * Affine.scale(width / new_width, height / new_height)
        
        height, width = new_height, new_width
    
    # Add an alpha (transparency) channel. Black pixels (no data) become transparent, so the map below shows through.
    if channels == 3:
        alpha = np.where(image.sum(axis=-1) > 0, 255, 0).astype(np.uint8)
        image = np.concatenate([image, alpha[..., None]], axis=-1)

    # The image is stored in its own coordinate system (e.g. UTM), but web maps use Web Mercator.
    # Work out the size and position of the image on the Web Mercator grid.
    left, top = transform @ (0, 0)
    right, bottom = transform @ (width, height)
    dst_transform, dst_width, dst_height = calculate_default_transform(crs, WEB_MERCATOR, width, height, left=min(left, right), bottom=min(top, bottom), right=max(left, right), top=max(top, bottom))
    warped = np.zeros((4, dst_height, dst_width), dtype=np.uint8)
    resampling = Resampling.nearest if categorical else Resampling.bilinear

    # Reprojecting ("warping") moves every pixel to its new place on the Web Mercator grid, one channel at a time
    for band in range(4):
        reproject(source=np.ascontiguousarray(image[..., band]), destination=warped[band], src_transform=transform, src_crs=crs, dst_transform=dst_transform, dst_crs=WEB_MERCATOR, resampling=resampling)

    # Save as PNG and store the bounds in a small JSON file next to it, so the map knows where to place the image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.moveaxis(warped, 0, -1), mode="RGBA").save(path, optimize=True)
    
    bounds = wgs84_bounds((dst_height, dst_width), dst_transform, WEB_MERCATOR)
    path.with_suffix(".bounds.json").write_text(bounds.model_dump_json(), encoding="utf-8")
    
    return bounds


def polygonize_mask(mask: np.ndarray, transform: Affine, crs, classes: list[int], path: Path, min_pixels: int = 4) -> Path | None:
    """Vectorise the given mask classes to a WGS84 GeoJSON. Returns None when nothing is affected."""
    # True for every pixel whose class is one of the requested classes (e.g. flooded)
    selected = np.isin(mask, classes)
    if not selected.any():
        return None

    # Ground area of one pixel. transform.a is the pixel width and transform.e the pixel height (negative, because rows go downwards).
    pixel_area = abs(transform.a * transform.e)

    # Turn groups of touching pixels into polygons (outlines) in map coordinates.
    # connectivity=8 means that diagonal neighbours also count as touching.
    records = [{"geometry": shape(geometry), "class": int(value)} for geometry, value in shapes(selected.astype(np.uint8), mask=selected, transform=transform, connectivity=8) if value == 1]

    # Drop tiny polygons smaller than min_pixels pixels. They are usually noise.
    frame = gpd.GeoDataFrame(records, crs=crs)
    frame = frame[frame.geometry.area >= min_pixels * pixel_area]
    if frame.empty:
        return None

    # GeoJSON is expected in latitude/longitude, so convert the polygons to EPSG:4326
    frame = frame.to_crs(epsg=4326)
    
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_file(path, driver="GeoJSON")
    
    return path
