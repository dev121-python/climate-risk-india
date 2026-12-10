"""Cities, locations, weights and thresholds used by the risk model."""

from dataclasses import dataclass, field

# Study period. Open-Meteo's archive (ERA5) goes back to 1940.
START_DATE = "2010-01-01"
END_DATE = "2023-12-31"
TIMEZONE = "Asia/Kolkata"

# Every daily variable the model needs, fetched in one request per location.
DAILY_VARIABLES = [
    "precipitation_sum",
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "et0_fao_evapotranspiration",
]

# Thresholds
HEAVY_RAIN_MM = 50          # IMD "heavy rain" is 64.5 mm; 50 mm is a common urban flooding threshold
DRY_DAY_MM = 1
HOT_DAY_C = 35
VERY_HOT_DAY_C = 40

# Score normalisers: the value at which each sub-risk reaches 1.0 (100).
ELEVATION_SAFE_M = 50       # at or above this, elevation adds no flood risk
EXTREME_RAIN_DAYS_MAX = 15  # heavy-rain days per year
APPARENT_TEMP_BASE_C = 28   # mean apparent max at which heat risk starts
APPARENT_TEMP_RANGE_C = 15  # ... and the span to reach full risk
HOT_DAYS_MAX = 30           # days > 35 °C per year
WATER_DEFICIT_MAX_MM = 1000 # annual ET0 minus rainfall
DRY_DAYS_MAX = 300          # dry days per year

# Risk bands: (high_above, medium_above)
COMPONENT_BANDS = (65, 35)
COMPOSITE_BANDS = (60, 35)


@dataclass(frozen=True)
class Location:
    name: str
    lat: float
    lon: float
    elevation_m: float | None = None  # None = look it up from Open-Meteo


@dataclass(frozen=True)
class City:
    name: str
    center: tuple[float, float]
    weights: dict[str, float]
    locations: list[Location] = field(default_factory=list)
    notes: str = ""


DEFAULT_WEIGHTS = {"flood": 0.40, "heat": 0.35, "drought": 0.25}

CITIES: dict[str, City] = {
    "mumbai": City(
        name="Mumbai",
        center=(19.05, 72.88),
        # Flood dominates; drought is not a real risk on the coast.
        weights={"flood": 0.65, "heat": 0.35, "drought": 0.0},
        locations=[
            Location("Colaba", 18.9067, 72.8147, 8.0),
            Location("Bandra West", 19.0596, 72.8295, 17.0),
            Location("Dharavi", 19.0390, 72.8527, 6.0),
            Location("Powai", 19.1176, 72.9060, 44.0),
            Location("Borivali", 19.2307, 72.8567, 15.0),
            Location("Navi Mumbai", 19.0368, 73.0158, 14.0),
        ],
        notes="Elevations measured with Open-Elevation in the exploration notebook.",
    ),
    "delhi": City(
        name="Delhi",
        center=(28.61, 77.21),
        weights={"flood": 0.30, "heat": 0.40, "drought": 0.30},
        locations=[
            Location("Connaught Place", 28.6315, 77.2167),
            Location("Yamuna Bank", 28.6230, 77.2730),
            Location("Dwarka", 28.5921, 77.0460),
            Location("Rohini", 28.7495, 77.0565),
            Location("Saket", 28.5245, 77.2066),
            Location("Mayur Vihar", 28.6077, 77.2944),
        ],
    ),
    "chennai": City(
        name="Chennai",
        center=(13.05, 80.24),
        weights={"flood": 0.50, "heat": 0.40, "drought": 0.10},
        locations=[
            Location("T. Nagar", 13.0418, 80.2341),
            Location("Velachery", 12.9815, 80.2180),
            Location("Adyar", 13.0012, 80.2565),
            Location("Anna Nagar", 13.0850, 80.2101),
            Location("Tambaram", 12.9249, 80.1000),
            Location("Ennore", 13.2146, 80.3203),
        ],
    ),
    "kolkata": City(
        name="Kolkata",
        center=(22.57, 88.36),
        weights={"flood": 0.50, "heat": 0.35, "drought": 0.15},
        locations=[
            Location("Park Street", 22.5539, 88.3525),
            Location("Salt Lake", 22.5867, 88.4171),
            Location("Behala", 22.4986, 88.3109),
            Location("Howrah", 22.5958, 88.2636),
            Location("Garia", 22.4630, 88.3880),
            Location("Dum Dum", 22.6420, 88.4220),
        ],
    ),
    "bengaluru": City(
        name="Bengaluru",
        center=(12.97, 77.59),
        weights={"flood": 0.35, "heat": 0.25, "drought": 0.40},
        locations=[
            Location("MG Road", 12.9757, 77.6050),
            Location("Bellandur", 12.9260, 77.6762),
            Location("Whitefield", 12.9698, 77.7500),
            Location("Yelahanka", 13.1007, 77.5963),
            Location("Jayanagar", 12.9250, 77.5938),
            Location("Electronic City", 12.8452, 77.6602),
        ],
    ),
}


def get_city(key: str) -> City:
    try:
        return CITIES[key.lower()]
    except KeyError:
        raise KeyError(f"Unknown city {key!r}. Known: {', '.join(CITIES)}") from None
