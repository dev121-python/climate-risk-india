"""Maps (folium) and charts (matplotlib)."""

from __future__ import annotations

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from climate_risk import config as C  # noqa: E402

LEVEL_COLORS = {"HIGH": "#dc2626", "MEDIUM": "#ea580c", "LOW": "#16a34a"}


def risk_map(scores: pd.DataFrame, city_key: str) -> folium.Map:
    """Bubble map: colour = composite risk level, size = composite score."""
    city = C.get_city(city_key)
    high, medium = C.COMPOSITE_BANDS
    m = folium.Map(location=list(city.center), zoom_start=11, tiles="OpenStreetMap")
    for _, r in scores.iterrows():
        color = LEVEL_COLORS[r["risk_level"]]
        popup = (
            f"<b>{r['location']}</b><br><br>"
            f"<b>Composite: {r['composite_score']}</b> ({r['risk_level']})<br><br>"
            f"Flood: {r['flood_risk']}<br>Heat: {r['heat_risk']}<br>"
            f"Drought: {r['drought_risk']}<br><br>"
            f"Elevation: {r['elevation_m']:.0f} m<br>"
            f"Heavy-rain days/yr: {r['extreme_rain_days_per_year']}<br>"
            f"Days &gt;35&deg;C/yr: {r['days_over_35c_per_year']}"
        )
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=max(4.0, r["composite_score"] / 4),
            color=color, fill=True, fill_color=color, fill_opacity=0.7,
            popup=folium.Popup(popup, max_width=240),
            tooltip=f"{r['location']}: {r['risk_level']} ({r['composite_score']})",
        ).add_to(m)

    w = city.weights
    legend = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:white;
         padding:12px;border-radius:8px;border:1px solid #ccc;font:13px sans-serif;">
      <b>{city.name} climate risk</b><br>
      <span style="color:{LEVEL_COLORS['HIGH']}">&#9679;</span> HIGH (&gt;{high})<br>
      <span style="color:{LEVEL_COLORS['MEDIUM']}">&#9679;</span> MEDIUM ({medium}-{high})<br>
      <span style="color:{LEVEL_COLORS['LOW']}">&#9679;</span> LOW (&le;{medium})<br>
      <small>Weights: flood {w['flood']:.0%}, heat {w['heat']:.0%}, drought {w['drought']:.0%}</small>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))
    return m


def climate_overview(daily: pd.DataFrame, title: str) -> plt.Figure:
    """Four panels: annual rain, heavy-rain days, annual max temperature with trend, monthly rain."""
    df = daily.assign(year=daily["date"].dt.year, month=daily["date"].dt.month)
    annual_rain = df.groupby("year")["precipitation_sum"].sum()
    heavy = (df["precipitation_sum"] > C.HEAVY_RAIN_MM).groupby(df["year"]).sum()
    annual_max = df.groupby("year")["temperature_2m_max"].max()
    monthly = df.groupby("month")["precipitation_sum"].mean().reindex(range(1, 13), fill_value=0)

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax[0, 0].bar(annual_rain.index, annual_rain.values, color="#2563eb")
    ax[0, 0].set(title="Annual rainfall (mm)", xlabel="Year", ylabel="mm")

    ax[0, 1].bar(heavy.index, heavy.values, color="#dc2626")
    ax[0, 1].set(title=f"Heavy-rain days per year (>{C.HEAVY_RAIN_MM} mm)", xlabel="Year",
                 ylabel="Days")

    ax[1, 0].plot(annual_max.index, annual_max.values, color="#ea580c", marker="o", lw=2)
    if len(annual_max) > 1:
        slope, intercept = np.polyfit(annual_max.index, annual_max.values, 1)
        ax[1, 0].plot(annual_max.index, slope * annual_max.index + intercept, "--",
                      color="#ea580c", alpha=0.5, label=f"Trend {slope * 10:+.2f} °C/decade")
        ax[1, 0].legend()
    ax[1, 0].set(title="Annual maximum temperature (°C)", xlabel="Year", ylabel="°C")

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax[1, 1].bar(months, monthly.values, color="#7c3aed")
    ax[1, 1].set(title="Average daily rainfall by month (mm)", xlabel="Month", ylabel="mm/day")

    fig.tight_layout()
    return fig


def score_chart(scores: pd.DataFrame, city_name: str) -> plt.Figure:
    """Grouped horizontal bars of flood/heat/drought plus composite per location."""
    df = scores.sort_values("composite_score")
    y = np.arange(len(df))
    h = 0.2
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(df) + 1.5))
    for i, (col, label, color) in enumerate([
        ("flood_risk", "Flood", "#2563eb"),
        ("heat_risk", "Heat", "#ea580c"),
        ("drought_risk", "Drought", "#a16207"),
        ("composite_score", "Composite", "#111827"),
    ]):
        ax.barh(y + (i - 1.5) * h, df[col], height=h, label=label, color=color)
    ax.set_yticks(y, df["location"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Risk score (0-100)")
    ax.set_title(f"{city_name}: climate risk by location")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
