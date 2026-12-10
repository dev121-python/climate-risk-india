import numpy as np
import pandas as pd
import pytest

from climate_risk import scoring
from climate_risk.scoring import (
    composite_score, drought_score, flood_score, heat_score, longest_run, risk_level,
)


@pytest.mark.parametrize("values,expected", [
    ([], 0),
    ([False, False], 0),
    ([True], 1),
    ([True, True, False, True], 2),
    ([False, True, True, True], 3),
    ([True, False, True, True, True, True, False], 4),
])
def test_longest_run(values, expected):
    assert longest_run(pd.Series(values, dtype=bool)) == expected


@pytest.mark.parametrize("score,level", [(66, "HIGH"), (65, "MEDIUM"), (36, "MEDIUM"), (35, "LOW")])
def test_risk_level_component_bands(score, level):
    assert risk_level(score) == level


def test_risk_level_composite_bands():
    assert risk_level(61, (60, 35)) == "HIGH"
    assert risk_level(60, (60, 35)) == "MEDIUM"


def test_flood_elevation_only(daily):
    # No heavy rain: score is 60% of the elevation risk. Dharavi at 6 m -> (1 - 6/50) * 60 = 52.8
    r = flood_score(daily(), elevation_m=6)
    assert r["flood_risk"] == 52.8
    assert r["extreme_rain_days_per_year"] == 0


def test_flood_rain_component(daily):
    # 15 heavy-rain days per year saturates rainfall risk; 50 m+ ground has no elevation risk.
    rain = lambda d: np.where((d.month == 7) & (d.day <= 15), 100.0, 0.0)
    r = flood_score(daily(rain=rain), elevation_m=80)
    assert r["extreme_rain_days_per_year"] == 15
    assert r["flood_risk"] == 40.0
    assert r["max_daily_rain_mm"] == 100


def test_flood_threshold_is_strictly_above_50mm(daily):
    assert flood_score(daily(rain=50.0), 100)["extreme_rain_days_per_year"] == 0


def test_heat_clamped_at_zero_in_cool_places(daily):
    r = heat_score(daily(tmax=24, apparent=22))
    assert r["heat_risk"] == 0.0


def test_heat_full(daily):
    r = heat_score(daily(tmax=41, apparent=45))
    assert r["heat_risk"] == 100.0
    assert r["days_over_40c_per_year"] == pytest.approx(365.5)


def test_heat_partial(daily):
    # apparent 35.5 -> (35.5 - 28) / 15 = 0.5 -> 35; no hot days.
    assert heat_score(daily(tmax=33, apparent=35.5))["heat_risk"] == 35.0


def test_drought(daily):
    # No rain, ET0 2 mm/day -> ~731 mm deficit/year (0.731 * 60) and every day dry (capped at 1 * 40).
    r = drought_score(daily(rain=0, et0=2))
    assert r["annual_water_deficit_mm"] == pytest.approx(731.0)
    assert r["drought_risk"] == pytest.approx(round(0.731 * 60 + 40, 1))
    assert r["longest_dry_spell_days"] == 731


def test_drought_negative_deficit_is_zero_risk(daily):
    r = drought_score(daily(rain=10, et0=3))
    assert r["drought_risk"] == 0.0
    assert r["longest_dry_spell_days"] == 0


def test_composite_matches_notebook_weights():
    # Dharavi in the notebook: flood 75.5, heat 29.2 with Mumbai weights 0.65/0.35 -> 59.3
    s = composite_score({"flood": 75.5, "heat": 29.2, "drought": 31.4},
                        {"flood": 0.65, "heat": 0.35, "drought": 0.0})
    assert s == 59.3


def test_composite_normalises_weights():
    assert composite_score({"flood": 80, "heat": 40}, {"flood": 2, "heat": 2}) == 60.0


def test_composite_rejects_zero_weights():
    with pytest.raises(ValueError):
        composite_score({"flood": 1}, {"flood": 0})


def test_score_location_has_everything(daily):
    row = scoring.score_location(daily(rain=5, tmax=32, apparent=36, et0=4), 12,
                                 {"flood": 0.5, "heat": 0.5, "drought": 0})
    for key in ["flood_risk", "heat_risk", "drought_risk", "composite_score", "risk_level",
                "flood_level", "heat_level", "drought_level"]:
        assert key in row
    assert row["composite_score"] == round((row["flood_risk"] + row["heat_risk"]) / 2, 1)
