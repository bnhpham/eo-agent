"""
Deterministic, geodesically correct area of segmentation masks.

Pixel areas are measured on the WGS84 ellipsoid, never in projected units.
Geographic rasters (EPSG:4326 and similar) get an exact geodesic area per row, because all pixels in a row share it.
Projected rasters (e.g. UTM) get the nominal pixel area divided by the projection's areal scale factor.
The factor is evaluated per block of pixels because it varies slowly across an AOI.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Geod, Proj, Transformer

GEOD = Geod(ellps="WGS84")
SCALE_BLOCK_PX = 32


@dataclass(frozen=True)
class AreaStats:
    area_km2: float
    area_km2_low: float         # uncertainty range: lowest value
    area_km2_high: float        # uncertainty range: highest value
    pixel_count: int
    boundary_pixel_count: int
    analysed_km2: float         # assessable area
    obscured_km2: float         # area excluded from analyses
    crs: str
    pixel_size_m: tuple[float, float] | None
    method: str                 # description of how the area was measured


# Ellipsoidal area in m^2 of every pixel of a north-up raster
def pixel_area_grid_m2(shape: tuple[int, int], transform: Affine, crs: CRS) -> np.ndarray:

    if transform.b != 0 or transform.d != 0:
        raise ValueError("rotated rasters are not supported")
    
    height, width = shape

    if crs.is_geographic:
        return _geographic_pixel_areas(height, width, transform, crs)
    if crs.is_projected:
        return _projected_pixel_areas(height, width, transform, crs)
    
    raise ValueError(f"unsupported CRS {crs.to_string()}")


# Calculate the actual real-world physical surface area (in m^2) in a satellite image:
# If you look at a digital image, all pixels look like uniform squares.
# However, when maps or satellite images are projected onto a curved Earth —
# or when using certain coordinate systems—the physical ground area covered by a single pixel can change depending on where it is located
# (e.g, pixels near the poles often represent different ground areas than pixels near the equator).
def _geographic_pixel_areas(height: int, width: int, transform: Affine, crs: CRS) -> np.ndarray:

    # Take whatever custom coordinate system the image is currently using and
    # Convert it into standard GPS coordinates (Latitude and Longitude, known as EPSG:4326)
    to_wgs84 = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    
    row_areas = np.empty(height, dtype=np.float64)

    # Looping Through the Rows
    # Because pixel sizes typically only change vertically (by latitude), we calculate the size row by row rather than 
    # doing it for every single pixel individually
    for row in range(height):
        
        # For each row, take the four corner coordinates and transform them to WGS84 lon/la
        x0, y0 = transform @ (0, row)
        x1, y1 = transform @ (1, row + 1)
        lons, lats = to_wgs84.transform([x0, x1, x1, x0], [y0, y0, y1, y1])

        # Calculate the true surface area (polygon) on a curved Earth (ellipsoid)
        area, _ = GEOD.polygon_area_perimeter(lons, lats)
        row_areas[row] = abs(area)

    # Since all pixels in the same row share roughly the same size, take that row's calculated area and duplicates it 
    # across all columns, returning a complete 2D grid matching the exact dimensions of the original image.
    return np.repeat(row_areas[:, None], width, axis=1)


# Calculate the actual real-world physical surface area (in m^2) in a satellite image,
# but designed for projected maps (where coordinates are measured in flat meters/ or feet, like UTM zones) rather than raw GPS coordinates
# Because flat maps distort the curved Earth (stretching some areas and shrinking others), 
# this function uses mathematical distortion factors to fix those inaccuracies
def _projected_pixel_areas(height: int, width: int, transform: Affine, crs: CRS) -> np.ndarray:

    # If the map uses meters, feet, etc.
    unit_factor = crs.axis_info[0].unit_conversion_factor
    
    # Multiply the width and height of a pixel to get its basic flat area on paper
    nominal_area = abs(transform.a * transform.e) * unit_factor**2

    # Sample the image in grid blocks (e.g., checking every 32 pixels instead of all of them)
    block_rows = np.arange(0, height, SCALE_BLOCK_PX) + min(SCALE_BLOCK_PX, height) / 2
    block_cols = np.arange(0, width, SCALE_BLOCK_PX) + min(SCALE_BLOCK_PX, width) / 2
    cols, rows = np.meshgrid(block_cols, block_rows)
    xs, ys = transform @ (cols, rows)

    # Convert those sampled points back into standard latitude/longitude
    to_wgs84 = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
    lons, lats = to_wgs84.transform(xs, ys)

    # "By how much is this specific part of the map stretched or squished because we flattened a round Earth?"
    factors = Proj(crs).get_factors(lons, lats)

    # It takes the basic flat pixel area (nominal_area) and divides it by the distortion factor.
    # If the map stretches a region by 5%, this correction scales the pixel area down to match reality.
    block_areas = nominal_area / np.asarray(factors.areal_scale, dtype=np.float64)

    # Since we only calculated the distortion for sampled blocks, we duplicate those block values back out to cover 
    # every individual pixel and cuts off any extra padding at the edges ([:height, :width])
    # --> return a complete grid of corrected pixel sizes
    expanded = np.repeat(np.repeat(block_areas, SCALE_BLOCK_PX, axis=0), SCALE_BLOCK_PX, axis=1)
    return expanded[:height, :width]


# Create a boundary mask: keep only the affected pixels that sit right on the outer edge of the region
# Affected pixels are pixels with at least one 4-connected neighbour
# (Top, Bottom, Left, and Right (not counting diagonals)) that is not affected.
def boundary_mask(affected: np.ndarray) -> np.ndarray:

    padded = np.pad(affected, 1, mode="constant", constant_values=False)
    
    # Check every pixel's 4 neighbors
    interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]

    # affected + not interior -> edge pixels (the ones most likely to be misclassified)
    return affected & ~interior


def compute_mask_area(mask: np.ndarray, transform: Affine, crs: CRS, affected_classes: list[int], invalid_classes: list[int]) -> AreaStats:
    
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    # Compute actual real-world physical surface area (in m^2)
    pixel_areas = pixel_area_grid_m2(mask.shape, transform, crs)

    affected = np.isin(mask, affected_classes)      # pixels we are interested
    invalid = np.isin(mask, invalid_classes)        # pixels that should be thrown out (e.g., cloud cover or missing data)
    boundary = boundary_mask(affected)              # outer edge pixels of the affected zone

    # Add up the real-world surface area of all affected pixels
    area_m2 = float(pixel_areas[affected].sum())
    boundary_m2 = float(pixel_areas[boundary].sum())

    # real-world physical width and height of a single pixel
    pixel_size = None
    if crs.is_projected:
        unit_factor = crs.axis_info[0].unit_conversion_factor
        pixel_size = (abs(transform.a) * unit_factor, abs(transform.e) * unit_factor)

    method = ("Geodesic per-row pixel area on the WGS84 ellipsoid (pyproj.Geod)" if crs.is_geographic
              else "Nominal pixel area corrected by the projection areal scale factor (pyproj), i.e. area on the WGS84 ellipsoid")
    
    return AreaStats(area_km2=area_m2 / 1e6,
                     area_km2_low=max(area_m2 - boundary_m2 / 2, 0.0) / 1e6,
                     area_km2_high=(area_m2 + boundary_m2 / 2) / 1e6,
                     pixel_count=int(affected.sum()),
                     boundary_pixel_count=int(boundary.sum()),
                     analysed_km2=float(pixel_areas[~invalid].sum()) / 1e6,
                     obscured_km2=float(pixel_areas[invalid].sum()) / 1e6,
                     crs=crs.to_string(),
                     pixel_size_m=pixel_size,
                     method=method)


# Return geodesic area in km^2 for each requested class.
# This feeds the class table in the UI.
def class_areas_km2(mask: np.ndarray, transform: Affine, crs: CRS, classes: list[int]) -> dict[int, float]:
    
    pixel_areas = pixel_area_grid_m2(mask.shape, transform, crs)
    return {value: float(pixel_areas[mask == value].sum()) / 1e6 for value in classes}


# Measure the area of a mask that is stored as a GeoTIFF file.
# The mask holds one class number per pixel (e.g. 1 = flooded).
# Pixels of affected_classes count as affected area. Pixels of invalid_classes (e.g. clouds) count as not assessable.
def area_from_geotiff(path: Path, affected_classes: list[int], invalid_classes: list[int]) -> AreaStats:

    with rasterio.open(path) as dataset:
        # Without a coordinate system we cannot tell how large a pixel is on the ground, so no area can be measured
        if dataset.crs is None:
            raise ValueError(f"{path.name} has no CRS")

        # Band 1 is the mask. The transform (pixel size and position) and the CRS are needed to turn pixels into km^2.
        mask = dataset.read(1)
        return compute_mask_area(mask, dataset.transform, CRS.from_user_input(dataset.crs), affected_classes, invalid_classes)
