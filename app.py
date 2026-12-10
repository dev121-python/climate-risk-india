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


st.title("Climate Risk India")
st.caption("Flood, heat and drought risk scores from 14 years of daily weather "
           "(Open-Meteo / ERA5) and ground elevation.")

with st.sidebar:
    key = st.selectbox("City", list(C.CITIES), format_func=lambda k: C.CITIES[k].name)
    years = st.slider("Years", 1990, 2024, (int(C.START_DATE[:4]), int(C.END_DATE[:4])))
    start, end = f"{years[0]}-01-01", f"{years[1]}-12-31"
    w = C.CITIES[key].weights
    st.markdown(f"**Weights** — flood {w['flood']:.0%}, heat {w['heat']:.0%}, "
                f"drought {w['drought']:.0%}")

city = C.get_city(key)
try:
    scores = cached_city(key, start, end)
except RuntimeError as e:
    st.error(str(e))
    st.stop()

top = scores.iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric("Highest risk", top["location"], f"{top['composite_score']} ({top['risk_level']})",
          delta_color="off")
c2.metric("City average", f"{scores['composite_score'].mean():.1f}")
c3.metric("HIGH-risk locations", int((scores["risk_level"] == "HIGH").sum()))

left, right = st.columns([3, 2])
with left:
    st_folium(visualize.risk_map(scores, key), height=480, use_container_width=True)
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
            st.write(f"**{name}**: composite **{r['composite_score']}** ({r['risk_level']}) — "
                     f"flood {r['flood_risk']}, heat {r['heat_risk']}, "
                     f"drought {r['drought_risk']}, elevation {r['elevation_m']:.0f} m")
