"""Command line: python -m climate_risk <command> ...

  cities                       list the built-in cities
  score  <city> [--csv FILE]   score every location in a city
  report <city> [--out DIR]    scores CSV + risk map + charts
  point  --lat --lon [--name] [--elevation] [--city]   score any spot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from climate_risk import config as C

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "outputs"


def _print_scores(df: pd.DataFrame) -> None:
    from climate_risk.analysis import SUMMARY_COLUMNS
    print(df[SUMMARY_COLUMNS].to_string(index=False))


def _progress(name: str) -> None:
    print(f"  fetching {name}...", file=sys.stderr)


def cmd_cities(_args) -> None:
    for key, city in C.CITIES.items():
        w = city.weights
        print(f"{key:10} {city.name:10} {len(city.locations)} locations  "
              f"weights flood {w['flood']:.2f} / heat {w['heat']:.2f} / drought {w['drought']:.2f}")


def cmd_score(args) -> None:
    from climate_risk.analysis import score_city
    df = score_city(args.city, args.start, args.end, progress=_progress)
    _print_scores(df)
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nSaved {args.csv}")


def cmd_report(args) -> None:
    from climate_risk import data, visualize
    from climate_risk.analysis import score_city

    city = C.get_city(args.city)
    key = args.city.lower()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = score_city(key, args.start, args.end, progress=_progress)
    _print_scores(df)

    paths = {
        "scores": out / f"{key}_risk_scores.csv",
        "map": out / f"{key}_risk_map.html",
        "chart": out / f"{key}_risk_scores.png",
        "overview": out / f"{key}_climate_overview.png",
    }
    df.to_csv(paths["scores"], index=False)
    visualize.risk_map(df, key).save(paths["map"])
    visualize.score_chart(df, city.name).savefig(paths["chart"], dpi=150, bbox_inches="tight")

    lat, lon = city.center
    daily = data.fetch_daily(lat, lon, args.start, args.end)
    title = f"{city.name} climate {args.start[:4]}-{args.end[:4]}"
    visualize.climate_overview(daily, title).savefig(paths["overview"], dpi=150,
                                                     bbox_inches="tight")
    print()
    for p in paths.values():
        print(f"Saved {p}")


def cmd_point(args) -> None:
    from climate_risk.analysis import score_point
    weights = C.get_city(args.city).weights if args.city else C.DEFAULT_WEIGHTS
    row = score_point(args.name, args.lat, args.lon, args.elevation, weights, args.start, args.end)
    width = max(len(k) for k in row)
    for k, v in row.items():
        print(f"{k:{width}}  {v}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="climate_risk", description="Climate risk scores for Indian cities.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_dates(sp):
        sp.add_argument("--start", default=C.START_DATE, help="YYYY-MM-DD (default %(default)s)")
        sp.add_argument("--end", default=C.END_DATE, help="YYYY-MM-DD (default %(default)s)")

    sub.add_parser("cities", help="list built-in cities").set_defaults(func=cmd_cities)

    sp = sub.add_parser("score", help="score a city's locations")
    sp.add_argument("city", choices=list(C.CITIES))
    sp.add_argument("--csv", help="also save the full table here")
    add_dates(sp)
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("report", help="scores, map and charts for a city")
    sp.add_argument("city", choices=list(C.CITIES))
    sp.add_argument("--out", default=str(DEFAULT_OUT), help="output folder (default data/outputs)")
    add_dates(sp)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("point", help="score any latitude/longitude")
    sp.add_argument("--lat", type=float, required=True)
    sp.add_argument("--lon", type=float, required=True)
    sp.add_argument("--name", default="Custom location")
    sp.add_argument("--elevation", type=float, help="metres; looked up if omitted")
    sp.add_argument("--city", choices=list(C.CITIES), help="use this city's weights")
    add_dates(sp)
    sp.set_defaults(func=cmd_point)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except RuntimeError as e:  # network failures from data.py
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
