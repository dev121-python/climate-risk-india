"""Open-Meteo downloads (free, no API key), cached on disk as CSV."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd
import requests

from climate_risk import config as C

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

_session = requests.Session()
_session.headers["User-Agent"] = "climate-risk-india"


def _get_json(url: str, params: dict, retries: int = 4, timeout: int = 60) -> dict:
    """GET with retries and backoff; Open-Meteo drops connections under load."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            last_error = e
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Open-Meteo request failed after {retries} tries: {last_error}")


def _cache_path(lat: float, lon: float, start: str, end: str, variables: list[str]) -> Path:
    key = hashlib.sha1(",".join(sorted(variables)).encode()).hexdigest()[:8]
    return CACHE_DIR / f"{lat:.4f}_{lon:.4f}_{start}_{end}_{key}.csv"


def fetch_daily(
    lat: float,
    lon: float,
    start: str = C.START_DATE,
    end: str = C.END_DATE,
    variables: list[str] | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Daily weather for one point, as a DataFrame with a ``date`` column."""
    variables = variables or C.DAILY_VARIABLES
    path = _cache_path(lat, lon, start, end, variables)
    if use_cache and path.exists():
        return pd.read_csv(path, parse_dates=["date"])

    data = _get_json(ARCHIVE_URL, {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(variables),
        "timezone": C.TIMEZONE,
    })
    daily = data["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(daily["time"]), **{v: daily[v] for v in variables}})
    # Rare gaps come back as null; treat missing rain as dry and drop rows with no temperature.
    if "precipitation_sum" in df:
        df["precipitation_sum"] = df["precipitation_sum"].fillna(0.0)
    df = df.dropna()

    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def fetch_elevations(points: list[tuple[float, float]]) -> list[float]:
    """Ground elevation in metres (Copernicus DEM, 90 m) for up to 100 points."""
    if not points:
        return []
    data = _get_json(ELEVATION_URL, {
        "latitude": ",".join(f"{lat}" for lat, _ in points),
        "longitude": ",".join(f"{lon}" for _, lon in points),
    })
    return [float(e) for e in data["elevation"]]
