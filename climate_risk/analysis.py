"""Score whole cities or single points, fetching data as needed."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from climate_risk import config as C
from climate_risk import data
from climate_risk.scoring import score_location

Fetcher = Callable[..., pd.DataFrame]
ElevationLookup = Callable[[list[tuple[float, float]]], list[float]]

SUMMARY_COLUMNS = [
    "location", "flood_risk", "heat_risk", "drought_risk", "composite_score", "risk_level",
]


def resolve_elevations(locations: list[C.Location], lookup: ElevationLookup) -> list[float]:
    """Use known elevations; look up only the missing ones, in one request."""
    missing = [loc for loc in locations if loc.elevation_m is None]
    found = dict(zip((l.name for l in missing), lookup([(l.lat, l.lon) for l in missing])))
    return [loc.elevation_m if loc.elevation_m is not None else found[loc.name] for loc in locations]


def score_point(
    name: str,
    lat: float,
    lon: float,
    elevation_m: float | None = None,
    weights: dict[str, float] | None = None,
    start: str = C.START_DATE,
    end: str = C.END_DATE,
    fetch: Fetcher | None = None,
    elevation_lookup: ElevationLookup | None = None,
) -> dict:
    fetch = fetch or data.fetch_daily
    if elevation_m is None:
        elevation_m = (elevation_lookup or data.fetch_elevations)([(lat, lon)])[0]
    df = fetch(lat, lon, start=start, end=end)
    row = score_location(df, elevation_m, weights or C.DEFAULT_WEIGHTS)
    return {"location": name, "lat": lat, "lon": lon, **row}


def score_city(
    city_key: str,
    start: str = C.START_DATE,
    end: str = C.END_DATE,
    fetch: Fetcher | None = None,
    elevation_lookup: ElevationLookup | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """One row per location, sorted from highest composite risk to lowest."""
    city = C.get_city(city_key)
    elevations = resolve_elevations(city.locations, elevation_lookup or data.fetch_elevations)
    rows = []
    for loc, elev in zip(city.locations, elevations):
        if progress:
            progress(loc.name)
        rows.append(score_point(
            loc.name, loc.lat, loc.lon, elev, city.weights, start, end, fetch, elevation_lookup,
        ))
    df = pd.DataFrame(rows).sort_values("composite_score", ascending=False, ignore_index=True)
    df.insert(0, "city", city.name)
    return df
