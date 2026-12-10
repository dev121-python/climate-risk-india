"""Download, compute features, score. Results are cached so the map reloads instantly."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from climate_risk.street import features as F
from climate_risk.street import model, sources
from climate_risk.street.areas import Area, get_area
from climate_risk.street.grid import Grid

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "street"
HOLLOW_WINDOW_M = 1000  # "lower than the land within ~500 m each way"
FEATURE_VERSION = 2     # bump when feature maths changes, to ignore old caches


@dataclass
class StreetMap:
    area: Area
    features: dict[str, np.ndarray]
    score: np.ndarray

    @property
    def grid(self) -> Grid:
        return self.area.grid

    def explain(self, lat: float, lon: float) -> dict | None:
        cell = self.grid.cell_of(lat, lon)
        if cell is None:
            return None
        info = model.explain(self.features, self.score, *cell)
        info["cell"] = cell
        return info


def compute_features(grid: Grid, dem_fine: np.ndarray, wc_fine: np.ndarray,
                     osm_water: np.ndarray) -> dict[str, np.ndarray]:
    elev = F.ground_elevation(dem_fine, sources.DEM_FACTOR).astype(np.float64)
    cover = F.land_cover_fractions(wc_fine, sources.WORLDCOVER_FACTOR)
    no_data = F.block_reduce((wc_fine == 0).astype(np.float32), sources.WORLDCOVER_FACTOR)

    # Cells to score: mostly land. Outlets: sea, lakes, creeks, mangroves. Mapped rivers and
    # open drains count as streams that land drains into, but not as outlets.
    land = (cover["water_fraction"] + no_data) < 0.5

    dy, dx = grid.cell_size_m
    window = max(3, int(round(HOLLOW_WINDOW_M / ((dy + dx) / 2))) | 1)
    return {
        "land": land,
        "elevation_m": elev,
        "relative_elevation_m": F.relative_elevation(elev, land, window),
        **F.drainage(elev, ~land, osm_water & land, (dy, dx)),
        **cover,
    }


def _cache_file(key: str, dem_path, raw: bool = False) -> Path:
    tag = "custom-dem" if dem_path else "copernicus"
    return CACHE_DIR / (f"{key}_{tag}_downloads.npz" if raw else f"{key}_{tag}_v{FEATURE_VERSION}.npz")


def build(
    key: str = "mumbai",
    dem_path: str | list[str] | None = None,
    use_cache: bool = True,
    weights: dict[str, float] | None = None,
    progress: Callable[[str], None] = lambda msg: None,
    loaders: dict[str, Callable] | None = None,
) -> StreetMap:
    """Street-level flood map for an area. `loaders` swaps the downloaders (for tests)."""
    area = get_area(key)
    grid = area.grid
    path = _cache_file(key.lower(), dem_path)

    if use_cache and path.exists():
        with np.load(path) as z:
            feats = {k: z[k] for k in z.files}
    else:
        load = {"dem": sources.load_dem, "worldcover": sources.load_worldcover,
                "osm_water": sources.load_osm_water, **(loaders or {})}
        raw = _cache_file(key.lower(), dem_path, raw=True)
        if use_cache and raw.exists():
            progress("Using saved downloads...")
            with np.load(raw) as z:
                dem, wc = z["dem"], z["worldcover"]
        else:
            progress("Elevation (Copernicus 30 m)...")
            dem = load["dem"](grid, dem_path)
            progress("Land cover (ESA WorldCover 10 m)...")
            wc = load["worldcover"](grid)
            if use_cache:
                raw.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(raw, dem=dem, worldcover=wc)
        progress("Rivers and drains (OpenStreetMap)...")
        water = load["osm_water"](grid, CACHE_DIR / f"{key.lower()}_osm_water.json" if use_cache else None)
        progress("Computing features and tracing water flow...")
        feats = compute_features(grid, dem, wc, water)
        if use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **feats)

    return StreetMap(area, feats, model.flood_score(feats, weights))
