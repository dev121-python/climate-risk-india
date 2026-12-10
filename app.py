"""Interactive dashboard: streamlit run app.py"""

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from climate_risk import config as C
from climate_risk import data, visualize
from climate_risk.analysis import SUMMARY_COLUMNS, score_city, score_point

st.set_page_config(page_title="Climate Risk India", page_icon="🌏", layout="wide")


@st.cache_data(show_spinner="Fetching climate data from Open-Meteo...")
def cached_city(key: str, start: str, end: str) -> pd.DataFrame:
    return score_city(key, start, end)


@st.cache_data(show_spinner="Fetching climate data from Open-Meteo...")
def cached_daily(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    return data.fetch_daily(lat, lon, start, end)


@st.cache_resource(show_spinner=False)
def cached_street(key: str, _progress=None):
    from climate_risk.street import build
    return build.build(key, progress=_progress or (lambda msg: None))


st.title("Climate Risk India")
city_tab, street_tab = st.tabs(["City overview", "Street-level flood (Mumbai)"])

# ---------------------------------------------------------------- city overview
with st.sidebar:
    st.header("City overview")
    key = st.selectbox("City", list(C.CITIES), format_func=lambda k: C.CITIES[k].name)
    years = st.slider("Years", 1990, 2024, (int(C.START_DATE[:4]), int(C.END_DATE[:4])))
    start, end = f"{years[0]}-01-01", f"{years[1]}-12-31"
    w = C.CITIES[key].weights
    st.markdown(f"**Weights**: flood {w['flood']:.0%}, heat {w['heat']:.0%}, "
                f"drought {w['drought']:.0%}")

with city_tab:
    st.caption("Flood, heat and drought risk scores from daily weather (Open-Meteo / ERA5) "
               "and ground elevation.")
    city = C.get_city(key)
    try:
        scores = cached_city(key, start, end)
    except RuntimeError as e:
        st.error(str(e))
        scores = None

if scores is not None:
    with city_tab:

        top = scores.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Highest risk", top["location"], f"{top['composite_score']} ({top['risk_level']})",
                  delta_color="off")
        c2.metric("City average", f"{scores['composite_score'].mean():.1f}")
        c3.metric("HIGH-risk locations", int((scores["risk_level"] == "HIGH").sum()))

        left, right = st.columns([3, 2])
        with left:
            st_folium(visualize.risk_map(scores, key), height=480, use_container_width=True,
                      key="city_map")
        with right:
            st.pyplot(visualize.score_chart(scores, city.name))

        st.subheader("Scores")
        st.dataframe(scores[SUMMARY_COLUMNS], hide_index=True, width="stretch")
        with st.expander("All indicators"):
            st.dataframe(scores, hide_index=True, width="stretch")
        st.download_button("Download CSV", scores.to_csv(index=False), f"{key}_risk_scores.csv")

        st.subheader(f"{city.name} climate {years[0]}-{years[1]}")
        st.pyplot(visualize.climate_overview(cached_daily(*city.center, start, end), city.name))

        st.subheader("Score any location")
        with st.form("point"):
            a, b, c = st.columns(3)
            lat = a.number_input("Latitude", value=city.center[0], format="%.4f")
            lon = b.number_input("Longitude", value=city.center[1], format="%.4f")
            name = c.text_input("Name", "My location")
            if st.form_submit_button("Score"):
                try:
                    r = score_point(name, lat, lon, weights=city.weights, start=start, end=end)
                except RuntimeError as e:
                    st.error(str(e))
                else:
                    st.write(f"**{name}**: composite **{r['composite_score']}** ({r['risk_level']}). "
                             f"Flood {r['flood_risk']}, heat {r['heat_risk']}, "
                             f"drought {r['drought_risk']}, elevation {r['elevation_m']:.0f} m")

# ---------------------------------------------------------------- street level
with street_tab:
    st.caption("Flood susceptibility for every ~90 m square, from 30 m elevation (Copernicus), "
               "10 m land cover (ESA WorldCover) and rivers and drains (OpenStreetMap). "
               "Click anywhere on the map to see why it scores what it does.")
    from climate_risk.street import build, render, validate

    if not build._cache_file("mumbai", None).exists() and not st.button("Build the Mumbai map"):
        st.info("The first build downloads about 50-150 MB of map data and takes a few minutes. "
                "After that it loads instantly.")
    else:
        try:
            with st.status("Building the street-level map (first time only)...") as status:
                sm = cached_street("mumbai", _progress=status.write)
                status.update(label="Street-level map ready", state="complete")
        except Exception as e:  # network or file errors from the downloads
            st.error(f"Could not build the map: {e}")
            st.stop()

        left, right = st.columns([3, 2])
        with left:
            clicked = st_folium(render.street_map(sm), height=620, use_container_width=True,
                                key="street_map", returned_objects=["last_clicked"])
        with right:
            pt = (clicked or {}).get("last_clicked")
            if not pt:
                st.markdown("#### Click the map")
                st.write("Pick any street to see its score and the reasons behind it.")
            else:
                info = sm.explain(pt["lat"], pt["lng"])
                if info is None:
                    st.write("Outside the mapped area.")
                elif info["score"] is None:
                    st.write("Water.")
                else:
                    st.metric("Flood susceptibility", f"{info['score']} / 100",
                              f"{info['level']}, higher than {info['percentile']:.0f}% of the city",
                              delta_color="off")
                    for reason in info["reasons"]:
                        st.write(f"- {reason}")
                    from climate_risk.street.model import FACTOR_NAMES, MECHANISM_NAMES
                    m1, m2 = st.columns(2)
                    for col, (k, v) in zip((m1, m2), info["mechanisms"].items()):
                        col.metric(MECHANISM_NAMES[k], f"{v * 100:.0f}")
                    st.bar_chart(pd.Series({FACTOR_NAMES[k]: v * 100 for k, v in
                                            info["factor_risks"].items()}, name="risk (0-100)"),
                                 horizontal=True)
                    st.caption(f"{pt['lat']:.5f}, {pt['lng']:.5f}")

        spots, summary = validate.check_spots(sm)
        if summary:
            st.subheader("Does it work? Check against known flooding spots")
            a, b, c = st.columns(3)
            a.metric("AUC", summary["auc"], help="Chance a known flooding spot scores higher than "
                     "a random place in the city. 0.5 = guessing, 1.0 = perfect.")
            b.metric("Spots in top 20%", f"{summary['in_top_20pct']} / {summary['spots']}")
            c.metric("Spots in top 10%", f"{summary['in_top_10pct']} / {summary['spots']}")
            st.dataframe(spots, hide_index=True, width="stretch")
            st.caption(sm.area.spots_source)
