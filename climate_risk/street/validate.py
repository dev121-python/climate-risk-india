"""Does the map rank places that really flood as high risk?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from climate_risk.street import model
from climate_risk.street.build import StreetMap

SEARCH_RADIUS_CELLS = 2  # ~180 m: absorbs approximate spot coordinates


def check_spots(sm: StreetMap) -> tuple[pd.DataFrame, dict]:
    """Score and city-wide percentile of each known flooding spot, plus summary numbers.

    Each spot takes the highest score within ~180 m, and so does every other cell when computing
    percentiles, so the comparison stays fair.
    """
    size = 2 * SEARCH_RADIUS_CELLS + 1
    filled = np.where(np.isnan(sm.score), -1.0, sm.score)
    local_max = ndimage.maximum_filter(filled, size=size, mode="nearest")
    land_vals = np.sort(local_max[sm.features["land"]])

    rows = []
    for spot in sm.area.flood_spots:
        cell = sm.grid.cell_of(spot.lat, spot.lon)
        if cell is None:
            continue
        s = float(local_max[cell])
        below = np.searchsorted(land_vals, s, side="left")
        equal = np.searchsorted(land_vals, s, side="right") - below
        pct = (below + equal / 2) / len(land_vals) * 100
        rows.append({"spot": spot.name, "score": round(s, 1), "percentile": round(pct, 1)})

    df = pd.DataFrame(rows).sort_values("percentile", ascending=False, ignore_index=True)
    if df.empty:
        return df, {}
    summary = {
        "spots": len(df),
        # Chance a known flooding spot outranks a random place in the city (0.5 = no skill)
        "auc": round(df["percentile"].mean() / 100, 3),
        "in_top_20pct": int((df["percentile"] >= 80).sum()),
        "in_top_10pct": int((df["percentile"] >= 90).sum()),
    }
    return df, summary


def diagnose(sm: StreetMap) -> pd.DataFrame:
    """Each factor (0-100) across the city vs at the known flooding spots.

    A factor that is high everywhere (city median near 100) can't tell places apart; a useful
    factor is clearly higher at the spots than in the city overall.
    """
    land = sm.features["land"]
    risks = {**model.factor_risks(sm.features), **model.mechanism_risks(sm.features)}
    risks["score"] = sm.score / 100
    cells = [sm.grid.cell_of(s.lat, s.lon) for s in sm.area.flood_spots]
    cells = [c for c in cells if c is not None]
    rows = []
    for name, arr in risks.items():
        city = arr[land] * 100
        spot = np.array([arr[c] for c in cells]) * 100 if cells else np.array([np.nan])
        rows.append({
            "factor": model.FACTOR_NAMES.get(name, model.MECHANISM_NAMES.get(name, "Final score")),
            "city_p10": round(float(np.nanpercentile(city, 10)), 0),
            "city_median": round(float(np.nanmedian(city)), 0),
            "city_p90": round(float(np.nanpercentile(city, 90)), 0),
            "spots_median": round(float(np.nanmedian(spot)), 0),
        })
    return pd.DataFrame(rows)
