import numpy as np
import pandas as pd
import pytest


def make_daily(years=(2020, 2021), rain=0.0, tmax=30.0, apparent=30.0, et0=4.0, seed=None):
    """Synthetic daily weather. Scalars give constant series; callables get the date index."""
    dates = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    n = len(dates)

    def series(v):
        if callable(v):
            return np.asarray(v(dates), dtype=float)
        return np.full(n, float(v))

    return pd.DataFrame({
        "date": dates,
        "precipitation_sum": series(rain),
        "temperature_2m_max": series(tmax),
        "temperature_2m_min": series(tmax) - 8,
        "apparent_temperature_max": series(apparent),
        "et0_fao_evapotranspiration": series(et0),
    })


@pytest.fixture
def daily():
    return make_daily


@pytest.fixture
def fake_fetch():
    """Stand-in for data.fetch_daily: wetter and hotter further south."""
    def fetch(lat, lon, start=None, end=None, **_):
        heavy = lambda d: np.where((d.month == 7) & (d.day <= int(30 - lat)), 80.0, 0.0)
        return make_daily(rain=heavy, tmax=60 - lat, apparent=62 - lat)
    return fetch


@pytest.fixture
def fake_elevations():
    calls = []

    def lookup(points):
        calls.append(points)
        return [10.0 for _ in points]

    lookup.calls = calls
    return lookup
