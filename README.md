# Climate Risk India

Flood, heat and drought risk scores for neighbourhoods in Indian cities, built from
14 years of daily weather and ground elevation. Free data, no API keys.

- **Data:** [Open-Meteo](https://open-meteo.com) historical archive (ERA5 reanalysis) for
  rain, temperature, "feels-like" temperature and evapotranspiration; Open-Meteo elevation
  (Copernicus 90 m DEM) for ground height.
- **Cities:** Mumbai, Delhi, Chennai, Kolkata, Bengaluru, with 6 locations each (add more in
  `climate_risk/config.py`), or any latitude/longitude.
- **Street level:** a ~90 m flood-susceptibility map of Mumbai, from 30 m elevation, 10 m
  land cover and mapped rivers and drains, checked against places known to flood.
- **Outputs:** score tables, interactive maps, charts, and a Streamlit dashboard.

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
python -m climate_risk street mumbai          # street-level flood map (see below)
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

## Street-level flood map (Mumbai)
City-wide weather can't tell one street from the next; the ground can. Every ~90 m square of
Mumbai (about 150,000 of them) gets a 0-100 flood-susceptibility score from:

| Factor | Source (free, no account) | What it captures |
|---|---|---|
| **Closed low spots**: how deep water would stand before it could drain away | [Copernicus GLO-30](https://registry.opendata.aws/copernicus-dem/) 30 m elevation | Saucers where rain pools (Hindmata, King's Circle) |
| Height compared with the land within ~500 m | Copernicus | Broader low-lying neighbourhoods |
| **Height above the creek, drain or sea a street drains to**, measured along the downhill path (HAND), and how far away it is | Copernicus + ESA WorldCover + OpenStreetMap rivers, creeks and open drains | Land that floods when a creek or nallah overflows |
| Ground height | Copernicus | Low land near sea and high-tide level |
| Built-up share | [ESA WorldCover](https://registry.opendata.aws/esa-worldcover-vito/) 10 m land cover | Paved ground: rain runs off instead of soaking in |

The downhill paths come from a standard "priority-flood" routing of water over the terrain,
which also gives the depth of every closed low spot.

These combine into two ways a street floods: **rain pooling** (closed low spots, hollows,
paving) and **overflow** (low land beside creeks, rivers or the sea). A square scores high if
either is high. Rainfall is left out because it is the same across the city at the resolution
available.

```bash
python -m climate_risk street mumbai
python -m climate_risk street mumbai --diagnose   # also show how each factor varies
```
The first run downloads about 50-150 MB, reading only the Mumbai part of each file, and takes
a few minutes; after that it is cached in `data/raw/street/`. It saves to `data/outputs/`:
- `mumbai_street_flood_map.html`: zoomable map with known flooding spots marked
- `mumbai_street_flood.png`: static image
- `mumbai_street_flood.tif`: GeoTIFF for QGIS or Google Earth
- `mumbai_flood_spot_check.csv`: the validation below

In the dashboard (`streamlit run app.py`, tab **Street-level flood**), click any street to
see its score and why.

**Does it work?** The run checks the map against 14 places that flood in most monsoons
(Hindmata, Milan Subway, Andheri Subway, King's Circle, Sion, Kurla and others). For each it
reports the share of the city that scores lower, and an **AUC**: the chance a known flooding
spot outscores a random place (0.5 = guessing, 1.0 = perfect). The spot coordinates are
approximate, so each spot takes the highest score within ~180 m, and every other square is
treated the same way. For a stronger test, add BMC's official flooding-spot list to
`climate_risk/street/areas.py`. Tuning the weights to these 14 spots would overfit, so treat
them as a check, not training data.

**Limits.**
- Copernicus measures the *surface*, including rooftops. Each square takes its lowest 30 m
  pixel to get nearer to street level, but dense areas stay noisy. For better results download
  [FABDEM](https://data.bris.ac.uk/data/dataset/s5hqmjcdj8yo2ibzi9b4ew3sn) (Copernicus with
  buildings removed, free for non-commercial use) tiles N18E072, N18E073, N19E072 and N19E073,
  then run with `--dem` followed by the four file paths.
- Road underpasses (Milan, Khar, Malad, Andheri subways) are ~20 m wide dips beneath railway
  embankments: too narrow for 30 m elevation data, which sees the embankment instead. Expect
  the map to miss them.
- Storm drains, pumping stations and recent works are not mapped; underground drains are
  missing from OpenStreetMap.
- This is susceptibility: where water would go. It is not a forecast of when.

## Project layout
```
climate_risk/
  config.py      cities, locations, weights, thresholds
  data.py        Open-Meteo downloads with retries and a CSV cache
  scoring.py     flood / heat / drought / composite formulas (pure functions)
  analysis.py    score a city or a single point
  visualize.py   folium risk map, matplotlib charts
  cli.py         python -m climate_risk ...
  street/        street-level flood map: grid, downloads, features, model, validation, map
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
