import pandas as pd
import pytest
import requests

from climate_risk import data


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.text = payload, status, str(payload)

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)


def archive_payload():
    return {"daily": {
        "time": ["2020-01-01", "2020-01-02", "2020-01-03"],
        "precipitation_sum": [1.0, None, 3.0],
        "temperature_2m_max": [30.0, 31.0, None],
    }}


def test_fetch_daily_parses_and_caches(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    calls = []

    def get(url, params, timeout):
        calls.append(params)
        return FakeResponse(archive_payload())

    monkeypatch.setattr(data._session, "get", get)
    vars_ = ["precipitation_sum", "temperature_2m_max"]
    df = data.fetch_daily(19.0, 72.8, "2020-01-01", "2020-01-03", variables=vars_)

    assert calls[0]["daily"] == "precipitation_sum,temperature_2m_max"
    assert list(df["precipitation_sum"]) == [1.0, 0.0]   # null rain -> 0, null temp row dropped
    assert pd.api.types.is_datetime64_any_dtype(df["date"])

    again = data.fetch_daily(19.0, 72.8, "2020-01-01", "2020-01-03", variables=vars_)
    assert len(calls) == 1                              # served from cache
    pd.testing.assert_frame_equal(df.reset_index(drop=True), again, check_dtype=False)


def test_retries_then_succeeds(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    responses = [requests.ConnectionError("reset"), FakeResponse({}, 503),
                 FakeResponse({"elevation": [6.0, 44.0]})]

    def get(url, params, timeout):
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(data._session, "get", get)
    assert data.fetch_elevations([(19.03, 72.85), (19.11, 72.90)]) == [6.0, 44.0]


def test_gives_up_with_clear_error(monkeypatch):
    def get(url, params, timeout):
        raise requests.ConnectionError("reset")

    monkeypatch.setattr(data._session, "get", get)
    with pytest.raises(RuntimeError, match="failed after 4 tries"):
        data.fetch_elevations([(1, 1)])


def test_no_points_no_request():
    assert data.fetch_elevations([]) == []
