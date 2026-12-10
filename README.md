# Climate Risk India

Flood, heat and drought risk scores for neighbourhoods in Indian cities, built from
14 years of daily weather and ground elevation. Free data, no API keys.

- **Data:** [Open-Meteo](https://open-meteo.com) historical archive (ERA5 reanalysis) for
  rain, temperature, "feels-like" temperature and evapotranspiration; Open-Meteo elevation
  (Copernicus 90 m DEM) for ground height.
- **Cities:** Mumbai, Delhi, Chennai, Kolkata, Bengaluru, with 6 locations each (add more in
  `climate_risk/config.py`), or any latitude/longitude.
- **Outputs:** score tables, an interactive risk map, charts, and a Streamlit dashboard.

## Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Use it
```bash
python -m climate_risk cities                 # list cities and their weights
python -m climate_risk score mumbai           # score table in the terminal
python -m climate_risk report mumbai          # CSV + map + charts in data/outputs/
python -m climate_risk point --lat 19.039 --lon 72.8527 --name Dharavi --city mumbai
streamlit run app.py                          # interactive dashboard
```
Add `--start 2000-01-01 --end 2024-12-31` to change the period. Downloads are cached in
`data/raw/`, so only the first run for a place needs the internet.

## How the scores work
Every score runs from 0 to 100.

| Risk | Made of | Full risk (100) at |
|---|---|---|
| **Flood** | 60% low ground + 40% heavy-rain days (>50 mm) | ground at sea level, 15+ heavy-rain days a year |
| **Heat** | 70% average "feels-like" daily max + 30% days over 35 °C | feels-like 43 °C average, 30+ hot days a year |
| **Drought** | 60% water deficit (evapotranspiration − rain) + 40% dry days (<1 mm) | 1000 mm yearly deficit, 300 dry days a year |

The **composite** is a weighted mean, with weights set for each city: in Mumbai flood
counts 65%, heat 35% and drought 0%, because the coast never runs short of rain; in Delhi
heat counts most. Bands: components are HIGH above 65 and MEDIUM above 35; the composite is
HIGH above 60 and MEDIUM above 35. All thresholds are in `climate_risk/config.py`.

**Limits.** ERA5 weather is on a ~10–25 km grid, so neighbourhoods a few km apart often
share the same weather. Within a city the differences come mostly from elevation, so the
flood score separates places best. Drainage, building density, the urban heat island and
tides are not modelled. These are screening scores for comparing places, not predictions.

## Project layout
```
climate_risk/
  config.py      cities, locations, weights, thresholds
  data.py        Open-Meteo downloads with retries and a CSV cache
  scoring.py     flood / heat / drought / composite formulas (pure functions)
  analysis.py    score a city or a single point
  visualize.py   folium risk map, matplotlib charts
  cli.py         python -m climate_risk ...
app.py           Streamlit dashboard
notebooks/       the original exploration (Mumbai)
tests/           pytest suite, no internet needed
data/outputs/    generated maps and charts
```

## Tests
```bash
python -m pytest
```
The tests use made-up weather in place of Open-Meteo, so they run offline.
