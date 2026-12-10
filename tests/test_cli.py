from climate_risk import cli, data


def test_cities(capsys):
    cli.main(["cities"])
    out = capsys.readouterr().out
    assert "mumbai" in out and "chennai" in out


def test_report_writes_all_outputs(monkeypatch, tmp_path, fake_fetch, fake_elevations, capsys):
    monkeypatch.setattr(data, "fetch_daily", fake_fetch)
    monkeypatch.setattr(data, "fetch_elevations", fake_elevations)
    cli.main(["report", "mumbai", "--out", str(tmp_path)])

    for name in ["mumbai_risk_scores.csv", "mumbai_risk_map.html",
                 "mumbai_risk_scores.png", "mumbai_climate_overview.png"]:
        assert (tmp_path / name).stat().st_size > 0, name
    html = (tmp_path / "mumbai_risk_map.html").read_text()
    assert "Dharavi" in html and "Mumbai climate risk" in html
    assert "Dharavi" in capsys.readouterr().out


def test_point(monkeypatch, fake_fetch, fake_elevations, capsys):
    monkeypatch.setattr(data, "fetch_daily", fake_fetch)
    monkeypatch.setattr(data, "fetch_elevations", fake_elevations)
    cli.main(["point", "--lat", "19", "--lon", "72.8", "--name", "Test", "--city", "mumbai"])
    out = capsys.readouterr().out
    assert "composite_score" in out and "Test" in out
