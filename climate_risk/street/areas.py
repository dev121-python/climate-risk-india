"""Areas mapped at street level, and known flooding spots used to check the map."""

from dataclasses import dataclass, field

from climate_risk.street.grid import Grid


@dataclass(frozen=True)
class FloodSpot:
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Area:
    name: str
    grid: Grid
    flood_spots: list[FloodSpot] = field(default_factory=list)
    spots_source: str = ""


AREAS = {
    "mumbai": Area(
        name="Mumbai",
        # Island city, western and eastern suburbs, Navi Mumbai and Thane creek
        grid=Grid(west=72.76, south=18.88, east=73.08, north=19.30),
        # Places that flood in most heavy monsoon spells, widely reported by BMC and the press.
        # Coordinates are approximate (within a few hundred metres); the check allows ~200 m.
        # Replace or extend with BMC's official chronic flooding-spot list for a stronger test.
        flood_spots=[
            FloodSpot("Hindmata, Dadar East", 19.0076, 72.8432),
            FloodSpot("Parel TT", 19.0040, 72.8420),
            FloodSpot("Gandhi Market, King's Circle", 19.0270, 72.8560),
            FloodSpot("Sion Circle", 19.0410, 72.8620),
            FloodSpot("Wadala, Antop Hill", 19.0260, 72.8670),
            FloodSpot("Kurla, LBS Marg", 19.0700, 72.8800),
            FloodSpot("Chembur station", 19.0620, 72.9000),
            FloodSpot("Bandra, Kalanagar", 19.0590, 72.8470),
            FloodSpot("Khar Subway", 19.0700, 72.8380),
            FloodSpot("Milan Subway, Santacruz", 19.0790, 72.8400),
            FloodSpot("Andheri Subway", 19.1180, 72.8470),
            FloodSpot("Malad Subway", 19.1860, 72.8470),
            FloodSpot("Byculla", 18.9790, 72.8330),
            FloodSpot("Nana Chowk, Grant Road", 18.9630, 72.8150),
        ],
        spots_source="Commonly reported chronic flooding spots; approximate coordinates.",
    ),
}


def get_area(key: str) -> Area:
    try:
        return AREAS[key.lower()]
    except KeyError:
        raise KeyError(f"No street-level map for {key!r} yet. Available: {', '.join(AREAS)}") from None
