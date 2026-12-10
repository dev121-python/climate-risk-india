"""A regular latitude/longitude grid, ~90 m cells (3 arc-seconds)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from rasterio.transform import from_origin


@dataclass(frozen=True)
class Grid:
    west: float
    south: float
    east: float
    north: float
    cell_deg: float = 1 / 1200  # 3 arc-seconds

    @property
    def shape(self) -> tuple[int, int]:
        rows = round((self.north - self.south) / self.cell_deg)
        cols = round((self.east - self.west) / self.cell_deg)
        return rows, cols

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.west, self.south, self.east, self.north

    @property
    def transform(self):
        return from_origin(self.west, self.north, self.cell_deg, self.cell_deg)

    def transform_at(self, factor: int):
        """Transform for the same area at `factor` times finer cells."""
        return from_origin(self.west, self.north, self.cell_deg / factor, self.cell_deg / factor)

    @property
    def cell_size_m(self) -> tuple[float, float]:
        """(north-south, east-west) cell size in metres at the grid's middle latitude."""
        dy = self.cell_deg * 111_320
        dx = dy * math.cos(math.radians((self.south + self.north) / 2))
        return dy, dx

    def cell_of(self, lat: float, lon: float) -> tuple[int, int] | None:
        """(row, col) of the cell holding a point, or None if outside the grid."""
        rows, cols = self.shape
        r = int((self.north - lat) / self.cell_deg)
        c = int((lon - self.west) / self.cell_deg)
        if 0 <= r < rows and 0 <= c < cols:
            return r, c
        return None

    def center_of(self, row: int, col: int) -> tuple[float, float]:
        return (self.north - (row + 0.5) * self.cell_deg,
                self.west + (col + 0.5) * self.cell_deg)

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self.shape
        lats = self.north - (np.arange(rows) + 0.5) * self.cell_deg
        lons = self.west + (np.arange(cols) + 0.5) * self.cell_deg
        return lats, lons
