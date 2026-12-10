"""Turn features into a 0-100 flood susceptibility score, and explain any cell."""

from __future__ import annotations

import numpy as np

# Two ways a street floods, each built from factors scaled 0-1:
#   pooling:  heavy rain collects in hollows, faster where the ground is paved
#   overflow: a creek, river, drain or the sea rises over low land next to it
# A street is at risk if either is high (combined as 1 - (1-a)(1-b)), so a deep hollow far
# from any creek still scores high. Weights are judgement calls, checked against known
# flooding spots in validate.py, not fitted.
WEIGHTS = {
    "pooling": {"sink": 0.45, "hollow": 0.35, "paved": 0.20},
    "overflow": {"low_vs_water": 0.60, "low_ground": 0.25, "near_water": 0.15},
}
FACTOR_NAMES = {
    "sink": "Closed low spot (water can't drain)",
    "hollow": "Lower than the neighbourhood",
    "paved": "Paved / built-up",
    "low_vs_water": "Low compared with nearby water",
    "low_ground": "Low ground",
    "near_water": "Close to water",
}
MECHANISM_NAMES = {"pooling": "Rain pooling", "overflow": "Creek / river / sea overflow"}

# Scale of each factor: the value at which it reaches full risk. Mumbai is flat and coastal,
# so these are tight: a few metres separate streets that flood from streets that don't.
SINK_FULL_M = 1.0                 # 1 m+ of standing water before it could spill out
HOLLOW_FULL_M = 3.0               # 3 m+ below the neighbourhood average
HEIGHT_ABOVE_WATER_SAFE_M = 3.0   # 3 m+ above the stream it drains to (along the flow path)
ELEVATION_SAFE_M = 6.0            # spring high tides reach ~2.5 m above mean sea level
NEAR_WATER_M = 300.0              # flow distance to that stream
# Height above water only matters near that water: full within 300 m, none past 1.5 km.
WATER_INFLUENCE_FULL_M = 300.0
WATER_INFLUENCE_ZERO_M = 1500.0


def factor_risks(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each factor scaled to 0-1."""
    clip = lambda a: np.clip(a, 0.0, 1.0)
    influence = clip((WATER_INFLUENCE_ZERO_M - f["water_distance_m"])
                     / (WATER_INFLUENCE_ZERO_M - WATER_INFLUENCE_FULL_M))
    return {
        "sink": clip(f["sink_depth_m"] / SINK_FULL_M),
        "low_vs_water": clip(1 - f["height_above_water_m"] / HEIGHT_ABOVE_WATER_SAFE_M) * influence,
        "hollow": clip(-f["relative_elevation_m"] / HOLLOW_FULL_M),
        "low_ground": clip(1 - f["elevation_m"] / ELEVATION_SAFE_M),
        "paved": clip(f["built_fraction"]),
        "near_water": clip(1 - f["water_distance_m"] / NEAR_WATER_M),
    }


def mechanism_risks(f: dict[str, np.ndarray], weights: dict | None = None) -> dict[str, np.ndarray]:
    """Each flooding mechanism, 0-1: the weighted mean of its factors."""
    weights = weights or WEIGHTS
    risks = factor_risks(f)
    out = {}
    for mech, ws in weights.items():
        total = sum(ws.values())
        out[mech] = (sum(risks[k] * w for k, w in ws.items()) / total if total > 0
                     else np.zeros_like(f["elevation_m"], dtype=float))
    return out


def flood_score(f: dict[str, np.ndarray], weights: dict | None = None) -> np.ndarray:
    """0-100 per cell; NaN on water."""
    safe = np.ones_like(f["elevation_m"], dtype=float)
    for risk in mechanism_risks(f, weights).values():
        safe = safe * (1 - risk)
    return np.where(f["land"], (1 - safe) * 100, np.nan)


def explain(f: dict[str, np.ndarray], score: np.ndarray, row: int, col: int) -> dict:
    """Plain numbers and sentences for one cell."""
    if not f["land"][row, col]:
        return {"score": None, "reasons": ["Water"]}
    v = {k: float(a[row, col]) for k, a in f.items() if k != "land"}
    risks = {k: float(a[row, col]) for k, a in factor_risks(f).items()}
    mechs = {k: float(a[row, col]) for k, a in mechanism_risks(f).items()}
    s = float(score[row, col])
    pct = float((np.nanmean(score <= s)) * 100)

    reasons = []
    hw, rel, dist = v["height_above_water_m"], v["relative_elevation_m"], v["water_distance_m"]
    if v["sink_depth_m"] >= 0.2:
        reasons.append(f"a closed low spot: water could stand {v['sink_depth_m']:.1f} m deep "
                       f"before it drains away")
    if dist <= WATER_INFLUENCE_ZERO_M:
        where = "the creek, drain or sea it drains to" if dist > 0 else "a creek or drain in this square"
        if hw < 0.5:
            reasons.append(f"at the level of {where}" + (f", {dist:.0f} m downhill" if dist else ""))
        else:
            reasons.append(f"{hw:.1f} m above {where}" + (f", {dist:.0f} m downhill" if dist else ""))
    elif np.isfinite(dist):
        reasons.append(f"far from rivers and creeks ({dist / 1000:.1f} km downhill)")
    if rel < -0.5:
        reasons.append(f"{-rel:.1f} m lower than the land around it (a hollow)")
    elif rel > 0.5:
        reasons.append(f"{rel:.1f} m higher than the land around it")
    reasons.append(f"ground about {v['elevation_m']:.1f} m above sea level")
    reasons.append(f"{v['built_fraction']:.0%} built-up, {v['tree_fraction']:.0%} trees")
    return {
        "score": round(s, 1),
        "percentile": round(pct, 1),
        "level": level(s),
        "values": v,
        "factor_risks": risks,
        "mechanisms": mechs,
        "reasons": reasons,
    }


def level(score: float) -> str:
    if score >= 60:
        return "HIGH"
    if score >= 35:
        return "MEDIUM"
    return "LOW"
