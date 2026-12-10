import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from climate_risk import cli
from climate_risk.street import areas, build, features as F, model, render, sources, validate
from climate_risk.street.areas import Area, FloodSpot
from climate_risk.street.grid import Grid

GRID = Grid(west=72.80, south=19.00, east=72.90, north=19.10)   # 120 x 120 cells
HOLLOW = (19.05, 72.85)        # centre of a 4 m deep bowl
HILL = (19.09, 72.83)          # high ground in the north-west
RIVER_LON = 72.88              # a river running north-south


def synthetic_dem(grid=GRID, factor=sources.DEM_FACTOR):
    rows, cols = grid.shape
    r, c = np.mgrid[0:rows * factor, 0:cols * factor] / factor
    lat = grid.north - (r + 0.5) * grid.cell_deg
    lon = grid.west + (c + 0.5) * grid.cell_deg
    dem = 8 + 60 * (lat - grid.south) * (grid.east - lon) * 20          # rises to the NW
    d_km = np.hypot((lat - HOLLOW[0]) * 111, (lon - HOLLOW[1]) * 105)
    dem -= 4 * np.exp(-(d_km / 0.4) ** 2)                               # the bowl
    dem += np.where((r % 3 == 1) & (c % 3 == 1), 15, 0)                 # rooftops on 1 pixel in 9
    dem[lon < grid.west + 0.01] = 0                                     # the sea
    return dem.astype(np.float32)


def synthetic_worldcover(grid=GRID, factor=sources.WORLDCOVER_FACTOR):
    rows, cols = grid.shape
    wc = np.full((rows * factor, cols * factor), F.WC_TREES, dtype=np.uint8)
    wc[: wc.shape[0] // 2, wc.shape[1] // 2:] = F.WC_BUILT       # paved north-east quarter
    wc[:, : int(0.01 / grid.cell_deg) * factor] = F.WC_WATER     # sea along the west edge
    return wc


def synthetic_osm(grid=GRID):
    return {"elements": [{"type": "way", "tags": {"waterway": "river"},
                          "geometry": [{"lat": grid.south, "lon": RIVER_LON},
                                       {"lat": grid.north, "lon": RIVER_LON}]}]}


@pytest.fixture
def test_area(monkeypatch, tmp_path):
    area = Area("Testville", GRID, [FloodSpot("Bowl", *HOLLOW), FloodSpot("Riverside", 19.02, 72.879)])
    monkeypatch.setitem(areas.AREAS, "testville", area)
    monkeypatch.setattr(build, "CACHE_DIR", tmp_path / "cache")
    return area


@pytest.fixture
def loaders():
    calls = []

    def dem(grid, path=None):
        calls.append("dem")
        return synthetic_dem(grid)

    def wc(grid, path=None):
        return synthetic_worldcover(grid)

    def osm(grid, cache=None):
        return sources.rasterize_water(sources.osm_shapes(synthetic_osm(grid)), grid)

    return {"dem": dem, "worldcover": wc, "osm_water": osm, "calls": calls}


def make(loaders, **kw):
    return build.build("testville", loaders={k: v for k, v in loaders.items() if k != "calls"}, **kw)


# ---------------------------------------------------------------- grid and features

def test_grid_basics():
    assert GRID.shape == (120, 120)
    assert GRID.cell_of(19.0999, 72.8001) == (0, 0)
    assert GRID.cell_of(19.0001, 72.8999) == (119, 119)
    assert GRID.cell_of(18.9, 72.85) is None
    lat, lon = GRID.center_of(*GRID.cell_of(*HOLLOW))
    assert abs(lat - HOLLOW[0]) < GRID.cell_deg and abs(lon - HOLLOW[1]) < GRID.cell_deg
    dy, dx = GRID.cell_size_m
    assert 90 < dy < 95 and 85 < dx < 90


def test_block_reduce_and_ground():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert F.block_reduce(a, 2).tolist() == [[2.5, 4.5], [10.5, 12.5]]
    assert F.ground_elevation(a, 2).tolist() == [[0, 2], [8, 10]]


def test_ground_elevation_ignores_rooftops():
    dem = synthetic_dem()
    ground = F.ground_elevation(dem, 3)
    assert ground.max() < 8 + 60 * 0.1 * 0.1 * 20 + 1   # rooftop +15 m never wins


def test_relative_elevation_finds_hollow_and_ignores_sea():
    elev = np.full((21, 21), 10.0)
    elev[10, 10] = 6.0
    land = np.ones_like(elev, dtype=bool)
    rel = F.relative_elevation(elev, land, 5)
    assert rel[10, 10] < -3 and abs(rel[0, 0]) < 1e-9
    # Sea at 0 m next to flat land: excluding water keeps the land at 0, not "raised"
    elev2 = np.full((10, 10), 5.0); elev2[:, :3] = 0
    land2 = np.ones_like(elev2, dtype=bool); land2[:, :3] = False
    assert np.allclose(F.relative_elevation(elev2, land2, 5)[:, 3:], 0)


def test_drainage_fills_a_pit():
    elev = np.full((5, 5), 5.0)
    elev[1:4, 1:4] = 4.0
    elev[2, 2] = 2.0
    none = np.zeros_like(elev, dtype=bool)
    d = F.drainage(elev, none, none, (1, 1))
    assert d["sink_depth_m"][2, 2] == pytest.approx(3.0)     # fills to the 5 m rim
    assert d["sink_depth_m"][1, 1] == pytest.approx(1.0)
    assert d["sink_depth_m"][0, 0] == 0
    assert np.isinf(d["height_above_water_m"][2, 2])         # drains off the map edge: unknown


def test_drainage_hand_along_slope_to_creek():
    elev = np.full((5, 7), 100.0)                  # high rim so water drains west, not off edges
    elev[1:4, 1:6] = np.arange(1, 6)               # land rising eastwards from 1 to 5 m
    elev[:, 0] = 0.0
    outlets = np.zeros_like(elev, dtype=bool); outlets[:, 0] = True
    d = F.drainage(elev, outlets, np.zeros_like(outlets), (10.0, 10.0), stream_area_km2=1e9)
    assert d["height_above_water_m"][2, 3] == pytest.approx(3.0)
    assert 30 <= d["water_distance_m"][2, 3] <= 3 * 10 * 2 ** 0.5
    assert d["water_distance_m"][2, 0] == 0
    assert d["drainage_area_km2"][2, 1] > d["drainage_area_km2"][2, 5]
    assert (d["sink_depth_m"] == 0).all()


def test_drainage_mapped_drain_is_a_stream():
    elev = np.full((5, 7), 100.0)
    elev[1:4, 1:6] = np.arange(1, 6) + 10.0
    elev[:, 0] = 0.0
    outlets = np.zeros_like(elev, dtype=bool); outlets[:, 0] = True
    drain = np.zeros_like(outlets); drain[1:4, 2] = True    # a nallah at 12 m
    d = F.drainage(elev, outlets, drain, (10.0, 10.0), stream_area_km2=1e9)
    assert d["height_above_water_m"][2, 4] == pytest.approx(2.0)   # 14 m above the 12 m drain
    assert d["height_above_water_m"][2, 1] == pytest.approx(11.0)  # downstream of it: the sea


def test_land_cover_fractions():
    wc = np.array([[50, 50, 10], [80, 95, 50], [0, 0, 0]], dtype=np.uint8)
    f = F.land_cover_fractions(wc, 3)
    assert f["built_fraction"][0, 0] == pytest.approx(3 / 9)
    assert f["water_fraction"][0, 0] == pytest.approx(2 / 9)


# ---------------------------------------------------------------- reading rasters and OSM

def write_tif(path, data, west, north, res, nodata=None):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1],
                       count=1, dtype=data.dtype, crs="EPSG:4326", nodata=nodata,
                       transform=from_origin(west, north, res, res)) as dst:
        dst.write(data, 1)


def test_read_mosaic_stitches_tiles_and_skips_missing(tmp_path):
    grid = Grid(72.9, 19.0, 73.1, 19.1, cell_deg=0.01)          # straddles 73 E
    a = tmp_path / "a.tif"; b = tmp_path / "b.tif"
    write_tif(a, np.full((10, 20), 5.0, np.float32), 72.8, 19.1, 0.01)
    write_tif(b, np.full((10, 20), 9.0, np.float32), 73.0, 19.1, 0.01)
    out = sources.read_mosaic([str(a), str(b), str(tmp_path / "missing.tif")], grid, 1,
                              sources.Resampling.nearest, 0.0, np.float32)
    assert out.shape == (10, 20)
    assert (out[:, :10] == 5).all() and (out[:, 10:] == 9).all()


def test_read_mosaic_all_missing_raises(tmp_path):
    with pytest.raises(RuntimeError, match="Could not open"):
        sources.read_mosaic([str(tmp_path / "x.tif")], GRID, 1, sources.Resampling.nearest,
                            0.0, np.float32)


def test_load_dem_and_worldcover_from_local_files(tmp_path):
    grid = Grid(72.80, 19.00, 72.82, 19.02)
    dem_path = tmp_path / "dem.tif"
    write_tif(dem_path, np.full((200, 200), 12.0, np.float32), 72.79, 19.03, 1 / 3600)
    dem = sources.load_dem(grid, str(dem_path))
    assert dem.shape == (grid.shape[0] * 3, grid.shape[1] * 3) and np.allclose(dem, 12)
    assert np.allclose(sources.load_dem(grid, [str(dem_path), str(tmp_path / "nope.tif")]), 12)

    wc_path = tmp_path / "wc.tif"
    write_tif(wc_path, np.full((600, 600), 50, np.uint8), 72.79, 19.03, 1 / 10800, nodata=0)
    wc = sources.load_worldcover(grid, str(wc_path))
    assert wc.shape == (grid.shape[0] * 9, grid.shape[1] * 9) and (wc == 50).all()


def test_tile_names():
    urls = sources._tiles(Grid(72.76, 18.88, 73.08, 19.30), 1, sources.DEM_URL)
    names = sorted(u.rsplit("/", 1)[1] for u in urls)
    assert names == [f"Copernicus_DSM_COG_10_N{la}_00_E{lo}_00_DEM.tif"
                     for la in ("18", "19") for lo in ("072", "073")]
    wc = sources._tiles(Grid(72.76, 18.88, 73.08, 19.30), 3, sources.WORLDCOVER_URL)
    assert len(wc) == 1 and wc[0].endswith("ESA_WorldCover_10m_2021_v200_N18E072_Map.tif")


def test_osm_shapes_and_rasterize():
    osm = {"elements": [
        {"type": "way", "tags": {"natural": "water"}, "geometry": [
            {"lat": 19.05, "lon": 72.85}, {"lat": 19.05, "lon": 72.86},
            {"lat": 19.06, "lon": 72.86}, {"lat": 19.05, "lon": 72.85}]},
        {"type": "relation", "tags": {"natural": "water"}, "members": [
            {"role": "outer", "geometry": [{"lat": 19.01, "lon": 72.81}, {"lat": 19.02, "lon": 72.82}]}]},
        {"type": "node", "lat": 1, "lon": 1},
    ]}
    shapes = sources.osm_shapes(osm)
    assert [s["type"] for s in shapes] == ["LineString", "Polygon", "LineString"]
    mask = sources.rasterize_water(shapes, GRID)
    assert mask[GRID.cell_of(19.052, 72.857)]                    # inside the pond
    assert not mask[GRID.cell_of(19.09, 72.89)]
    assert not sources.rasterize_water([], GRID).any()


def test_overpass_query_has_bbox():
    q = sources.overpass_query(GRID)
    assert "(19.0,72.8,19.1,72.9)" in q and "drain" in q


# ---------------------------------------------------------------- the whole pipeline

def test_pipeline_ranks_hollow_and_riverside_above_hill(test_area, loaders):
    sm = make(loaders)
    hollow = sm.explain(*HOLLOW)
    hill = sm.explain(*HILL)
    riverside = sm.explain(19.02, 72.879)
    assert hollow["score"] > hill["score"] + 30
    assert hollow["level"] in ("MEDIUM", "HIGH")
    assert hollow["mechanisms"]["pooling"] > hollow["mechanisms"]["overflow"]
    assert riverside["mechanisms"]["overflow"] > riverside["mechanisms"]["pooling"]
    assert riverside["score"] > hill["score"]
    assert hollow["values"]["relative_elevation_m"] < -1.5
    assert any("hollow" in r for r in hollow["reasons"])
    assert any("closed low spot" in r for r in hollow["reasons"])
    assert hollow["values"]["sink_depth_m"] > 1
    assert sm.explain(19.05, 72.801)["score"] is None              # sea
    assert sm.explain(30, 80) is None


def test_far_water_does_not_count():
    f = {"height_above_water_m": np.array([0.0, 0.0, 0.0]),
         "water_distance_m": np.array([100.0, 900.0, 3000.0]),
         "relative_elevation_m": np.zeros(3), "elevation_m": np.full(3, 20.0),
         "built_fraction": np.zeros(3), "sink_depth_m": np.zeros(3)}
    assert model.factor_risks(f)["low_vs_water"].tolist() == [1.0, 0.5, 0.0]


def test_either_mechanism_is_enough():
    base = {"land": np.ones(2, bool), "elevation_m": np.full(2, 30.0),
            "water_distance_m": np.full(2, 5000.0), "height_above_water_m": np.full(2, 30.0),
            "built_fraction": np.zeros(2), "sink_depth_m": np.zeros(2)}
    deep_hollow = {**base, "relative_elevation_m": np.array([-3.0, 0.0]),
                   "sink_depth_m": np.array([1.5, 0.0])}
    s = model.flood_score(deep_hollow)
    assert s[0] == pytest.approx(80.0) and s[1] == 0.0      # closed saucer alone -> HIGH
    creek_side = {**base, "relative_elevation_m": np.zeros(2),
                  "water_distance_m": np.array([0.0, 5000.0]),
                  "height_above_water_m": np.array([0.0, 30.0]), "elevation_m": np.array([0.0, 30.0])}
    assert model.flood_score(creek_side)[0] == pytest.approx(100.0)
    both = {**creek_side, "relative_elevation_m": np.array([-3.0, -3.0])}
    assert model.flood_score(both)[1] == pytest.approx(35.0)


def test_paved_raises_score(test_area, loaders):
    sm = make(loaders)
    paved = sm.features["built_fraction"]
    assert paved[GRID.cell_of(19.09, 72.89)] == 1 and paved[GRID.cell_of(19.01, 72.89)] == 0


def test_cache_is_used(test_area, loaders, monkeypatch):
    make(loaders)
    make(loaders)
    assert loaders["calls"] == ["dem"]
    make(loaders, use_cache=False)
    assert loaders["calls"] == ["dem", "dem"]
    # A model change (new feature version) reuses the saved downloads instead of re-downloading
    monkeypatch.setattr(build, "FEATURE_VERSION", 99)
    make(loaders)
    assert loaders["calls"] == ["dem", "dem"]


def test_score_range_and_water_nan(test_area, loaders):
    sm = make(loaders)
    land = sm.features["land"]
    assert np.isnan(sm.score[~land]).all()
    assert np.nanmin(sm.score) >= 0 and np.nanmax(sm.score) <= 100


def test_weights_change_scores(test_area, loaders):
    only_paved = {"pooling": {"paved": 1.0}, "overflow": {}}
    sm = make(loaders, weights=only_paved)
    assert sm.explain(19.09, 72.89)["score"] == 100.0


def test_validation_on_synthetic_city(test_area, loaders):
    sm = make(loaders)
    df, summary = validate.check_spots(sm)
    assert summary["spots"] == 2
    assert summary["auc"] > 0.8
    assert df.iloc[0]["percentile"] > 80
    diag = validate.diagnose(sm)
    assert {"city_median", "spots_median"} <= set(diag.columns)
    assert diag.iloc[-1]["factor"] == "Final score"


def test_render_and_cli(test_area, loaders, monkeypatch, tmp_path, capsys):
    sm = make(loaders)
    rgba = render.score_rgba(sm.score)
    assert rgba.shape == (*GRID.shape, 4) and (rgba[..., 3][~sm.features["land"]] == 0).all()
    html = render.street_map(sm).get_root().render()
    assert "data:image/png;base64" in html and "Bowl" in html

    monkeypatch.setattr(areas, "AREAS", {"testville": test_area})
    monkeypatch.setattr(build, "build", lambda *a, **k: sm)
    cli.main(["street", "testville", "--out", str(tmp_path), "--diagnose"])
    for name in ["testville_street_flood_map.html", "testville_street_flood.png",
                 "testville_street_flood.tif", "testville_flood_spot_check.csv"]:
        assert (tmp_path / name).stat().st_size > 0, name
    out = capsys.readouterr().out
    assert "AUC" in out and "Bowl" in out and "city_median" in out
    with rasterio.open(tmp_path / "testville_street_flood.tif") as t:
        assert t.shape == GRID.shape
