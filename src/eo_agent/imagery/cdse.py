"""
Copernicus Data Space Ecosystem (CDSE) provider: Sentinel Hub Catalog API (search) and Process API (analysis-grade bands).

Uses the same OAuth client credentials as the ESA EVE CDSE MCP server.
Process API DN values are harmonized by Sentinel Hub, so DN = 10000 * reflectance across processing baselines.
"""

import threading
import time
from datetime import date, datetime

import numpy as np
import requests
from rasterio.io import MemoryFile

from eo_agent.imagery.base import FetchedScene, Product, ProviderError, SceneCandidate, TargetGrid
from eo_agent.imagery.scl import scl_masks
from eo_agent.schemas import BBox

# TOKEN_URL hands out login tokens. CATALOG_URL lists which satellite images exist.
# PROCESS_URL cuts out an area of an image and returns its pixel values.
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOG_URL = "https://sh.dataspace.copernicus.eu/catalog/v1/search"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
MAX_PROCESS_PX = 2500   # the Process API returns at most 2500 x 2500 pixels per request
TIMEOUT_S = 120


# Sentinel Hub needs a small JavaScript program ("evalscript") that says which bands to return for each pixel.
# This one returns the raw values (DN, digital numbers) of the requested bands unchanged.
# Example for bands ["B04", "SCL"]: read B04 and SCL, output 2 bands, every pixel returns [s.B04, s.SCL].
def _band_evalscript(bands: list[str], sample_type: str) -> str:
    inputs = ", ".join(f'"{band}"' for band in bands)
    outputs = ", ".join(f"s.{band}" for band in bands)
    return ("//VERSION=3\n"
            f"function setup() {{ return {{ input: [{{ bands: [{inputs}], units: \"DN\" }}], output: {{ bands: {len(bands)}, sampleType: \"{sample_type}\" }} }}; }}\n"
            f"function evaluatePixel(s) {{ return [{outputs}]; }}\n")


class CdseProvider:
    name = "cdse"

    def __init__(self, client_id: str, client_secret: str, session: requests.Session | None = None):
        self._client_id = client_id
        self._client_secret = client_secret
        self._session = session or requests.Session()
        self._token: str | None = None
        self._token_expiry = 0.0
        self._lock = threading.Lock()

    def product_for(self, disaster_type: str) -> Product:
        # NDVI and true-colour images use surface reflectance (L2A). 
        return "sentinel-2-l2a"

    # CDSE needs a login token for every request.
    # A new token is only requested when the old one is about to expire (60 s safety margin).
    # The lock stops two threads from requesting a token at the same time.
    def _access_token(self) -> str:
        with self._lock:
            if self._token and time.monotonic() < self._token_expiry - 60:
                return self._token
            
            try:
                response = self._session.post(TOKEN_URL, data={"grant_type": "client_credentials", "client_id": self._client_id, "client_secret": self._client_secret}, timeout=30)
            except requests.RequestException as exc:
                raise ProviderError(f"CDSE authentication request failed: {exc}") from exc
            
            if response.status_code != 200:
                raise ProviderError(f"CDSE authentication failed (HTTP {response.status_code}). Check CDSE_CLIENT_ID and CDSE_CLIENT_SECRET.")
            
            payload = response.json()
            self._token = payload["access_token"]
            # The token is valid for "expires_in" seconds (default 10 minutes)
            self._token_expiry = time.monotonic() + float(payload.get("expires_in", 600))
            
            return self._token

    # Send a POST request with the login token and turn HTTP errors into a ProviderError with a readable message
    def _post(self, url: str, body: dict, accept: str = "application/geo+json") -> requests.Response:
        headers = {"Authorization": f"Bearer {self._access_token()}", "Accept": accept}
        try:
            response = self._session.post(url, json=body, headers=headers, timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            raise ProviderError(f"CDSE request failed: {exc}") from exc
        
        # HTTP 429 means "too many requests"
        if response.status_code == 429:
            raise ProviderError("CDSE rate limit or monthly quota exceeded (HTTP 429)")
        
        if response.status_code >= 400:
            raise ProviderError(f"CDSE API error HTTP {response.status_code}: {response.text[:300]}")
        
        return response

    def search(self, bbox: BBox, start: date, end: date, product: Product, max_cloud_pct: float) -> list[SceneCandidate]:
        # Cloud screening relies on the L2A scene classification, so candidates always come from the L2A catalog.
        # bbox is the area of interest (west, south, east, north in degrees) and datetime is the time window.
        # The filter keeps only scenes whose cloud cover is at most max_cloud_pct percent.
        body = {"bbox": bbox.as_list(),
                "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
                "collections": ["sentinel-2-l2a"],
                "limit": 100,
                "filter": {"op": "<=", "args": [{"property": "eo:cloud_cover"}, max_cloud_pct]},
                "filter-lang": "cql2-json"}
        
        candidates: list[SceneCandidate] = []

        # Results come in pages of up to 100. Fetch at most 10 pages and stop when there is no "next" page.
        for _ in range(10):
            payload = self._post(CATALOG_URL, body).json()

            # Each feature is one satellite image (scene) with its capture time and cloud cover
            for feature in payload.get("features", []):
                properties = feature.get("properties", {})
                acquired_at = datetime.fromisoformat(properties["datetime"].replace("Z", "+00:00"))
                candidates.append(SceneCandidate(provider="cdse", product=product, acquired_at=acquired_at, scene_ids=[feature["id"]], cloud_cover_pct=properties.get("eo:cloud_cover")))
            
            next_token = payload.get("context", {}).get("next")
            if next_token is None:
                break
            body["next"] = next_token
        
        return candidates

    # Download the pixel values of the given bands for one day, cut to the target grid
    def _process(self, collection: str, grid: TargetGrid, day: date, bands: list[str], sample_type: str) -> np.ndarray:

        if grid.width > MAX_PROCESS_PX or grid.height > MAX_PROCESS_PX:
            raise ProviderError(f"AOI grid {grid.width}x{grid.height} px exceeds the Process API limit of {MAX_PROCESS_PX} px")
        
        left, bottom, right, top = grid.bounds

        # The area is given in the grid's own coordinate system (identified by its EPSG number), so the returned pixels line up exactly with the grid.
        # timeRange covers the whole day. If several images overlap, "leastCC" puts the one with the least cloud cover on top.
        # harmonizeValues makes values comparable across older and newer processing versions of the satellite data.
        # Bands with larger pixels (e.g. 20 m instead of 10 m) are smoothly upsampled to the grid.
        # The result is a GeoTIFF with exactly grid.width x grid.height pixels.
        body = {"input": {"bounds": {"bbox": [left, bottom, right, top],
                                     "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{grid.crs.to_epsg()}"}},
                          "data": [{"type": collection,
                                    "dataFilter": {"timeRange": {"from": f"{day.isoformat()}T00:00:00Z", "to": f"{day.isoformat()}T23:59:59Z"},
                                                   "mosaickingOrder": "leastCC"},
                                    "processing": {"harmonizeValues": True,
                                                   "upsampling": "BILINEAR"}}]},
                "output": {"width": grid.width,
                           "height": grid.height,
                           "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
                "evalscript": _band_evalscript(bands, sample_type)}
        
        response = self._post(PROCESS_URL, body, accept="image/tiff")
        # Read the GeoTIFF straight from memory without writing it to disk
        with MemoryFile(response.content) as memfile, memfile.open() as dataset:
            return dataset.read()

    def screen(self, candidate: SceneCandidate, grid: TargetGrid) -> tuple[float, float]:
        """(cloud_fraction, valid_fraction) of the AOI from the L2A scene classification."""
        # SCL (scene classification layer) labels every pixel, e.g. cloud, cloud shadow, water, vegetation or no data.
        # scl_masks turns it into a cloud mask and a mask of usable pixels.
        scl = self._process("sentinel-2-l2a", grid, candidate.acquired_date, ["SCL"], "UINT8")[0]
        cloud, valid = scl_masks(scl)
        count = int(valid.sum())

        # The cloud fraction is measured among usable pixels only. If no pixel is usable, the scene counts as fully cloudy.
        return (float(cloud.sum() / count) if count else 1.0), float(valid.mean())

    def fetch(self, candidate: SceneCandidate, grid: TargetGrid, bands: list[str]) -> FetchedScene:
        
        day = candidate.acquired_date
        
        # L2A is corrected for the atmosphere and shows the light reflected by the ground (surface reflectance).
        # Fetch the bands, the SCL and dataMask (1 where the satellite has data) in one request.
        if candidate.product == "sentinel-2-l2a":
            stack = self._process("sentinel-2-l2a", grid, day, [*bands, "SCL", "dataMask"], "UINT16")
            reflectance, scl, data_mask = stack[: len(bands)], stack[len(bands)], stack[len(bands) + 1]

        # L1C is not corrected for the atmosphere and has no SCL band, so the SCL is fetched separately from L2A
        else:
            stack = self._process("sentinel-2-l1c", grid, day, [*bands, "dataMask"], "UINT16")
            reflectance, data_mask = stack[: len(bands)], stack[len(bands)]
            scl = self._process("sentinel-2-l2a", grid, day, ["SCL"], "UINT8")[0]
        
        cloud, valid = scl_masks(scl)
        
        # Harmonisation clips deep clear water to 0 in some bands. Only pixels without any signal are no data, like in the Earth Search provider.
        valid &= data_mask.astype(bool) & np.any(reflectance > 0, axis=0)
        # Usable pixels get at least 1, so 0 always means "no data"
        reflectance = np.where(valid, np.maximum(reflectance, 1), 0).astype(np.uint16)
        
        return FetchedScene(candidate=candidate, grid=grid, bands=bands, reflectance=reflectance, cloud=cloud & valid, valid=valid)
