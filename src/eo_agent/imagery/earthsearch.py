"""
Element84 Earth Search provider: public Sentinel-2 L2A Cloud-Optimized GeoTIFFs on AWS, no credentials required.

Used when CDSE credentials are missing or CDSE fails.
"""

from datetime import date, datetime

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from eo_agent.imagery.base import REFLECTANCE_SCALE, FetchedScene, Product, ProviderError, SceneCandidate, TargetGrid
from eo_agent.imagery.scl import scl_masks
from eo_agent.schemas import BBox

EARTH_SEARCH_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
# Earth Search names the bands by colour instead of the Sentinel-2 band numbers.
# B08 is near infrared (nir), B11 and B12 are short-wave infrared (swir) and SCL is the scene classification layer.
ASSET_KEYS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B8A": "nir08", "B11": "swir16", "B12": "swir22", "SCL": "scl"}
# Settings for GDAL, the library rasterio uses to read files over the internet.
# The AWS bucket is public, so requests are not signed. Failed downloads are retried and downloaded parts are cached.
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "AWS_NO_SIGN_REQUEST": "YES", "GDAL_HTTP_MAX_RETRY": "3", "GDAL_HTTP_RETRY_DELAY": "1",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif", "GDAL_HTTP_MULTIPLEX": "YES", "VSI_CACHE": "TRUE"}


class EarthSearchProvider:
    name = "earth-search"

    def __init__(self, url: str = EARTH_SEARCH_URL):
        self._url = url

    def product_for(self, disaster_type: str) -> Product:
        return "sentinel-2-l2a"

    # Ask the STAC catalog (a searchable list of satellite images) for scenes over the area and time window
    # whose cloud cover is at most max_cloud_pct percent
    def search(self, bbox: BBox, start: date, end: date, product: Product, max_cloud_pct: float) -> list[SceneCandidate]:
        try:
            client = Client.open(self._url)
            search = client.search(collections=[COLLECTION],
                                   bbox=bbox.as_list(),
                                   datetime=f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
                                   query={"eo:cloud_cover": {"lte": max_cloud_pct}}, max_items=300)
            items = list(search.items())
        
        except Exception as exc:
            raise ProviderError(f"Earth Search catalog request failed: {exc}") from exc
        
        # Each STAC item is kept in payload, because it holds the download links of the bands that screen() and fetch() need later
        candidates = []
        for item in items:
            acquired_at = item.datetime or datetime.fromisoformat(item.properties["datetime"].replace("Z", "+00:00"))
            candidates.append(SceneCandidate(provider="earth-search",
                                             product="sentinel-2-l2a",
                                             acquired_at=acquired_at,
                                             scene_ids=[item.id],
                                             cloud_cover_pct=item.properties.get("eo:cloud_cover"),
                                             payload=[item]))
        return candidates

    # Read one band of a scene, resampled to the target grid.
    # An asset is one file of a scene, here one Cloud-Optimized GeoTIFF per band.
    @staticmethod
    def _read_asset(item, band: str, grid: TargetGrid, resampling: Resampling) -> tuple[np.ndarray, float, float]:
        asset = item.assets.get(ASSET_KEYS[band])
        if asset is None:
            raise ProviderError(f"scene {item.id} has no asset for band {band}")
        
        # The file stores integers. The real surface reflectance is value * scale + offset.
        raster_bands = asset.extra_fields.get("raster:bands") or [{}]
        scale = float(raster_bands[0].get("scale", 1.0))
        offset = float(raster_bands[0].get("offset", 0.0))
        
        # Earth Search already removed the baseline 04.00+ BOA offset from these COGs but still advertises it in raster:bands.
        if item.properties.get("earthsearch:boa_offset_applied"):
            offset = 0.0

        # WarpedVRT reprojects the band on the fly into the grid's coordinate system, position and pixel size.
        # Only the part of the file that covers the grid is downloaded. 0 marks pixels without data.
        with rasterio.open(asset.href) as source, WarpedVRT(source, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height, resampling=resampling, src_nodata=0, nodata=0) as vrt:
            return vrt.read(1), scale, offset

    # Build the scene classification layer (SCL) for the grid.
    # One day can consist of several tiles. Each pixel takes its value from the first tile that covers it.
    # Nearest neighbour keeps the class numbers intact (blending a cloud pixel and a water pixel makes no sense).
    def _scl(self, items: list, grid: TargetGrid) -> np.ndarray:
        scl = np.zeros((grid.height, grid.width), dtype=np.uint8)
        
        for item in items:
            tile_scl, _, _ = self._read_asset(item, "SCL", grid, Resampling.nearest)
            empty = scl == 0
            scl[empty] = tile_scl[empty]
        
        return scl

    # Return the fraction of cloudy pixels among the usable ones and the fraction of usable pixels in the area
    def screen(self, candidate: SceneCandidate, grid: TargetGrid) -> tuple[float, float]:
        try:
            with rasterio.Env(**GDAL_ENV):
                scl = self._scl(candidate.payload, grid)
        except rasterio.RasterioIOError as exc:
            raise ProviderError(f"Earth Search read failed: {exc}") from exc
        
        cloud, valid = scl_masks(scl)
        count = int(valid.sum())
        
        return (float(cloud.sum() / count) if count else 1.0), float(valid.mean())

    def fetch(self, candidate: SceneCandidate, grid: TargetGrid, bands: list[str]) -> FetchedScene:
        reflectance = np.zeros((len(bands), grid.height, grid.width), dtype=np.uint16)
        scl = np.zeros((grid.height, grid.width), dtype=np.uint8)
        try:
            with rasterio.Env(**GDAL_ENV):
                # Mosaic same-day tiles: a pixel is filled by the first tile that has data for it.
                for item in candidate.payload:
                    tile_scl, _, _ = self._read_asset(item, "SCL", grid, Resampling.nearest)
                    # Only pixels that are still empty and covered by this tile are filled. Tiles that add nothing are skipped.
                    fill = (scl == 0) & (tile_scl != 0)
                    if not fill.any():
                        continue
                    scl[fill] = tile_scl[fill]
                    for index, band in enumerate(bands):
                        # Reflectance bands use bilinear resampling, which blends neighbouring pixels smoothly
                        digital_numbers, scale, offset = self._read_asset(item, band, grid, Resampling.bilinear)

                        # Convert to surface reflectance (the share of sunlight reflected by the ground, roughly 0 to 1).
                        # Then bring it to the project's integer scale (REFLECTANCE_SCALE). Values are at least 1, so 0 can mean "no data".
                        surface_reflectance = digital_numbers.astype(np.float32) * scale + offset
                        scaled = np.clip(np.round(surface_reflectance * REFLECTANCE_SCALE), 1, 65535).astype(np.uint16)

                        # Pixels that are 0 in the file have no data and stay 0
                        reflectance[index][fill] = np.where(digital_numbers[fill] > 0, scaled[fill], 0)

        except rasterio.RasterioIOError as exc:
            raise ProviderError(f"Earth Search read failed: {exc}") from exc

        # A pixel is usable only if the SCL says so and every band has data. Unusable pixels are set to 0.
        cloud, valid = scl_masks(scl)
        valid &= np.all(reflectance > 0, axis=0)
        reflectance[:, ~valid] = 0
        
        return FetchedScene(candidate=candidate, grid=grid, bands=bands, reflectance=reflectance, cloud=cloud & valid, valid=valid)
