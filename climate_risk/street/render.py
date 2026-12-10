"""Colour the score grid and put it on a folium map."""

from __future__ import annotations

import base64
import io

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from climate_risk.street.build import StreetMap  # noqa: E402

CMAP = "YlOrRd"


def score_rgba(score: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """RGBA image (uint8) of the score; water is transparent."""
    rgba = plt.get_cmap(CMAP)(np.nan_to_num(score / 100, nan=0.0))
    rgba[..., 3] = np.where(np.isnan(score), 0.0, alpha)
    return (rgba * 255).astype(np.uint8)


def png_data_url(rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def street_map(sm: StreetMap, spots: bool = True) -> folium.Map:
    g = sm.grid
    m = folium.Map(location=[(g.south + g.north) / 2, (g.west + g.east) / 2], zoom_start=12,
                   tiles="OpenStreetMap", control_scale=True)
    folium.raster_layers.ImageOverlay(
        image=png_data_url(score_rgba(sm.score)),
        bounds=[[g.south, g.west], [g.north, g.east]],
        name="Flood susceptibility", interactive=False, zindex=1,
    ).add_to(m)

    if spots and sm.area.flood_spots:
        layer = folium.FeatureGroup(name="Known flooding spots")
        for s in sm.area.flood_spots:
            info = sm.explain(s.lat, s.lon)
            score = info["score"] if info else None
            folium.CircleMarker(
                [s.lat, s.lon], radius=6, color="#1e3a8a", weight=2, fill=True,
                fill_color="#3b82f6", fill_opacity=0.9,
                tooltip=f"{s.name} (known flooding spot): score {score}",
            ).add_to(layer)
        layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    legend = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:white;padding:10px 12px;
         border-radius:8px;border:1px solid #ccc;font:13px sans-serif;width:230px">
      <b>{sm.area.name}: street-level flood susceptibility</b><br>
      <div style="height:12px;margin:6px 0;border-radius:3px;
           background:linear-gradient(to right,{','.join(_css_stops())})"></div>
      <div style="display:flex;justify-content:space-between"><span>0 low</span><span>100 high</span></div>
      <small>~90 m cells. From terrain, water and land cover; rainfall is the same across the city
      so it is left out. <span style="color:#1e3a8a">&#9679;</span> known flooding spots.</small>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))
    return m


def _css_stops(n: int = 6) -> list[str]:
    cmap = plt.get_cmap(CMAP)
    return [matplotlib.colors.to_hex(cmap(i / (n - 1))) for i in range(n)]


def static_png(sm: StreetMap) -> plt.Figure:
    g = sm.grid
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(sm.score, cmap=CMAP, vmin=0, vmax=100,
                   extent=[g.west, g.east, g.south, g.north])
    for s in sm.area.flood_spots:
        ax.plot(s.lon, s.lat, "o", ms=5, mfc="#3b82f6", mec="#1e3a8a")
    ax.set_title(f"{sm.area.name}: street-level flood susceptibility (~90 m)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.colorbar(im, ax=ax, shrink=0.6, label="Score (0-100)")
    fig.tight_layout()
    return fig


def save_geotiff(sm: StreetMap, path) -> None:
    """Score as a GeoTIFF, for QGIS or Google Earth."""
    import rasterio
    rows, cols = sm.grid.shape
    with rasterio.open(path, "w", driver="GTiff", height=rows, width=cols, count=1,
                       dtype="float32", crs="EPSG:4326", transform=sm.grid.transform,
                       nodata=np.nan, compress="deflate") as dst:
        dst.write(sm.score.astype(np.float32), 1)
