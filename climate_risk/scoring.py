"""Risk scores from daily weather. Pure functions: a DataFrame in, numbers out.

The input DataFrame has a datetime ``date`` column plus the daily variables
listed in ``config.DAILY_VARIABLES``. Every score is 0-100.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from climate_risk import config as C


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _n_years(df: pd.DataFrame) -> int:
    return max(1, df["date"].dt.year.nunique())


def longest_run(mask: pd.Series) -> int:
    """Length of the longest run of True values."""
    values = np.asarray(mask, dtype=bool)
    if not values.any():
        return 0
    # Positions where a run starts or ends, padded so edge runs are counted.
    edges = np.diff(np.concatenate(([0], values.astype(int), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max())


def risk_level(score: float, bands: tuple[float, float] = C.COMPONENT_BANDS) -> str:
    high, medium = bands
    if score > high:
        return "HIGH"
    if score > medium:
        return "MEDIUM"
    return "LOW"


def flood_score(df: pd.DataFrame, elevation_m: float) -> dict:
    """Low ground plus frequent heavy rain. Elevation 60%, rainfall 40%."""
    years = _n_years(df)
    rain = df["precipitation_sum"]
    extreme_days = (rain > C.HEAVY_RAIN_MM).sum() / years

    elevation_risk = _clip01(1 - elevation_m / C.ELEVATION_SAFE_M)
    rainfall_risk = _clip01(extreme_days / C.EXTREME_RAIN_DAYS_MAX)
    score = round((elevation_risk * 0.6 + rainfall_risk * 0.4) * 100, 1)
    return {
        "flood_risk": score,
        "elevation_m": float(elevation_m),
        "avg_annual_rain_mm": round(float(rain.sum() / years), 0),
        "extreme_rain_days_per_year": round(float(extreme_days), 1),
        "max_daily_rain_mm": float(rain.max()),
    }


def heat_score(df: pd.DataFrame) -> dict:
    """Humid heat (apparent temperature) 70%, hot days over 35 °C 30%."""
    years = _n_years(df)
    tmax = df["temperature_2m_max"]
    apparent = df["apparent_temperature_max"].mean()
    hot_days = (tmax > C.HOT_DAY_C).sum() / years
    very_hot_days = (tmax > C.VERY_HOT_DAY_C).sum() / years

    temp_risk = _clip01((apparent - C.APPARENT_TEMP_BASE_C) / C.APPARENT_TEMP_RANGE_C)
    extreme_heat_risk = _clip01(hot_days / C.HOT_DAYS_MAX)
    score = round((temp_risk * 0.7 + extreme_heat_risk * 0.3) * 100, 1)
    return {
        "heat_risk": score,
        "avg_max_temp_c": round(float(tmax.mean()), 1),
        "avg_apparent_max_c": round(float(apparent), 1),
        "days_over_35c_per_year": round(float(hot_days), 1),
        "days_over_40c_per_year": round(float(very_hot_days), 1),
    }


def drought_score(df: pd.DataFrame) -> dict:
    """Water deficit (ET0 minus rain) 60%, dry days 40%."""
    years = _n_years(df)
    rain = df["precipitation_sum"]
    deficit = df["et0_fao_evapotranspiration"] - rain
    annual_deficit = deficit.groupby(df["date"].dt.year).sum().mean()
    dry = rain < C.DRY_DAY_MM
    dry_days = dry.sum() / years

    deficit_risk = _clip01(annual_deficit / C.WATER_DEFICIT_MAX_MM)
    dry_day_risk = _clip01(dry_days / C.DRY_DAYS_MAX)
    score = round((deficit_risk * 0.6 + dry_day_risk * 0.4) * 100, 1)
    return {
        "drought_risk": score,
        "dry_days_per_year": round(float(dry_days), 1),
        "annual_water_deficit_mm": round(float(annual_deficit), 1),
        "longest_dry_spell_days": longest_run(dry),
    }


def composite_score(scores: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted mean of the flood/heat/drought scores. Weights are normalised."""
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("weights must add up to more than 0")
    return round(sum(scores[k] * w for k, w in weights.items()) / total, 1)


def score_location(df: pd.DataFrame, elevation_m: float, weights: dict[str, float]) -> dict:
    """All three components, the composite and the risk levels for one place."""
    row = {**flood_score(df, elevation_m), **heat_score(df), **drought_score(df)}
    parts = {"flood": row["flood_risk"], "heat": row["heat_risk"], "drought": row["drought_risk"]}
    row["composite_score"] = composite_score(parts, weights)
    row["risk_level"] = risk_level(row["composite_score"], C.COMPOSITE_BANDS)
    for k in parts:
        row[f"{k}_level"] = risk_level(parts[k])
    return row
