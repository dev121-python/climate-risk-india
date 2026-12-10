"""Downloads: Copernicus 30 m elevation, ESA WorldCover 10 m land cover, OpenStreetMap water.

All free, no accounts. The rasters are cloud-optimised GeoTIFFs on AWS Open Data, so only the
part covering the area is read over HTTP, not the whole file.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import RasterioIOError
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject

from climate_risk.street.grid import Grid

WGS84 = CRS.from_epsg(4326)
DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
           "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif")
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

DEM_FACTOR = 3        # 1 arc-second (~30 m) pixels per grid cell, each way
WORLDCOVER_FACTOR = 9  # ~10 m pixels per grid cell, each way

WATERWAYS = "river|stream|canal|drain|tidal_channel"


def _gdal_env() -> rasterio.Env:
    opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }
    if "CURL_CA_BUNDLE" not in os.environ:
        try:  # GDAL's curl on Windows may not find system certificates
            import certifi
            opts["CURL_CA_BUNDLE"] = certifi.where()
        except ImportError:
            pass
    return rasterio.Env(**opts)


def _tiles(grid: Grid, step: int, url: str) -> list[str]:
    """URLs of the step x step degree tiles touching the grid (named by south-west corner)."""
    urls = []
    for lat in range(math.floor(grid.south / step) * step, math.ceil(grid.north), step):
        for lon in range(math.floor(grid.west / step) * step, math.ceil(grid.east), step):
            urls.append(url.format(ns="N" if lat >= 0 else "S", lat=abs(lat),
                                   ew="E" if lon >= 0 else "W", lon=abs(lon)))
    return urls


def read_mosaic(sources: list[str], grid: Grid, factor: int, resampling: Resampling,
                fill: float, dtype) -> np.ndarray:
    """Read and stitch rasters onto the grid at `factor` x finer cells.

    `sources` can be URLs or local files. A missing tile (all-sea tiles don't exist) is skipped
    and its area keeps `fill`.
    """
    rows, cols = grid.shape
    out = np.full((rows * factor, cols * factor), fill, dtype=dtype)
    have = np.zeros(out.shape, dtype=bool)
    opened = 0
    with _gdal_env():
        for src_path in sources:
            path = f"/vsicurl/{src_path}" if src_path.startswith("http") else src_path
            try:
                src = rasterio.open(path)
            except RasterioIOError:
                continue
            with src:
                opened += 1
                part = np.full(out.shape, np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1), destination=part,
                    dst_transform=grid.transform_at(factor), dst_crs=WGS84,
                    src_nodata=src.nodata, dst_nodata=np.nan, resampling=resampling,
                )
            ok = np.isfinite(part) & ~have
            out[ok] = part[ok].astype(dtype)
            have |= ok
    if opened == 0:
        raise RuntimeError(f"Could not open any of: {', '.join(sources)}")
    return out


def load_dem(grid: Grid, dem_path: str | list[str] | None = None) -> np.ndarray:
    """Elevation (m) at ~30 m. Default: Copernicus GLO-30. `dem_path`: local GeoTIFF(s),
    e.g. FABDEM tiles (Copernicus with buildings and trees removed), which suit cities better."""
    if isinstance(dem_path, str):
        dem_path = [dem_path]
    sources = list(dem_path) if dem_path else _tiles(grid, 1, DEM_URL)
    return read_mosaic(sources, grid, DEM_FACTOR, Resampling.bilinear, 0.0, np.float32)


def load_worldcover(grid: Grid, path: str | None = None) -> np.ndarray:
    """ESA WorldCover 2021 class codes at ~10 m (0 = no data, which is open sea)."""
    sources = [path] if path else _tiles(grid, 3, WORLDCOVER_URL)
    return read_mosaic(sources, grid, WORLDCOVER_FACTOR, Resampling.nearest, 0, np.uint8)


def overpass_query(grid: Grid) -> str:
    s, w, n, e = grid.south, grid.west, grid.north, grid.east
    bbox = f"({s},{w},{n},{e})"
    return (f'[out:json][timeout:180];('
            f'way["waterway"~"^({WATERWAYS})$"]{bbox};'
            f'way["natural"="water"]{bbox};'
            f'relation["natural"="water"]{bbox};'
            f');out geom;')


def fetch_osm_water(grid: Grid) -> dict:
    """Raw Overpass JSON for rivers, creeks, open drains (nallahs) and ponds."""
    from climate_risk.data import _get_json  # shared retry logic
    return _get_json(OVERPASS_URL, {"data": overpass_query(grid)}, timeout=240)


def osm_shapes(osm: dict) -> list[dict]:
    """GeoJSON geometries from Overpass `out geom` JSON: lines, plus polygons for closed rings."""
    shapes = []

    def add(coords_latlon, closed_ok):
        pts = [(p["lon"], p["lat"]) for p in coords_latlon if p]
        if len(pts) < 2:
            return
        shapes.append({"type": "LineString", "coordinates": pts})
        if closed_ok and len(pts) >= 4 and pts[0] == pts[-1]:
            shapes.append({"type": "Polygon", "coordinates": [pts]})

    for el in osm.get("elements", []):
        tags = el.get("tags", {})
        if el["type"] == "way" and "geometry" in el:
            add(el["geometry"], tags.get("natural") == "water")
        elif el["type"] == "relation":
            for m in el.get("members", []):
                if m.get("geometry"):
                    add(m["geometry"], m.get("role") == "outer")
    return shapes


def rasterize_water(shapes: list[dict], grid: Grid) -> np.ndarray:
    """True where a mapped river, drain or pond touches a cell."""
    if not shapes:
        return np.zeros(grid.shape, dtype=bool)
    return rasterize(((s, 1) for s in shapes), out_shape=grid.shape, transform=grid.transform,
                     fill=0, all_touched=True, dtype=np.uint8).astype(bool)


def load_osm_water(grid: Grid, cache: Path | None = None) -> np.ndarray:
    if cache and cache.exists():
        osm = json.loads(cache.read_text())
    else:
        osm = fetch_osm_water(grid)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(osm))
    return rasterize_water(osm_shapes(osm), grid)
