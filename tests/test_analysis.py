import pytest

from climate_risk import config as C
from climate_risk.analysis import resolve_elevations, score_city, score_point


def test_score_city_mumbai_uses_known_elevations(fake_fetch, fake_elevations):
    df = score_city("mumbai", fetch=fake_fetch, elevation_lookup=fake_elevations)
    assert fake_elevations.calls == [[]] or fake_elevations.calls == []
    assert len(df) == 6
    assert list(df["composite_score"]) == sorted(df["composite_score"], reverse=True)
    dharavi = df.set_index("location").loc["Dharavi"]
    assert dharavi["elevation_m"] == 6.0
    assert (df["city"] == "Mumbai").all()


def test_score_city_looks_up_missing_elevations_once(fake_fetch, fake_elevations):
    df = score_city("delhi", fetch=fake_fetch, elevation_lookup=fake_elevations)
    assert len(fake_elevations.calls) == 1
    assert len(fake_elevations.calls[0]) == len(C.CITIES["delhi"].locations)
    assert (df["elevation_m"] == 10.0).all()


def test_resolve_elevations_mixed(fake_elevations):
    locs = [C.Location("a", 1, 1, 5.0), C.Location("b", 2, 2), C.Location("c", 3, 3, 7.0)]
    assert resolve_elevations(locs, fake_elevations) == [5.0, 10.0, 7.0]
    assert fake_elevations.calls == [[(2, 2)]]


def test_score_point(fake_fetch, fake_elevations):
    r = score_point("x", 19.0, 72.8, fetch=fake_fetch, elevation_lookup=fake_elevations)
    assert r["location"] == "x" and r["elevation_m"] == 10.0
    assert 0 <= r["composite_score"] <= 100


def test_unknown_city():
    with pytest.raises(KeyError, match="Known"):
        C.get_city("atlantis")


def test_city_weights_are_valid():
    for city in C.CITIES.values():
        assert set(city.weights) == {"flood", "heat", "drought"}
        assert sum(city.weights.values()) == pytest.approx(1.0)
        assert city.locations
