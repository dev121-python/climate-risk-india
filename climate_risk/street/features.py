"""Terrain and land-cover features on the grid. Pure numpy/scipy, no downloads."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# ESA WorldCover classes
WC_TREES, WC_BUILT, WC_WATER, WC_WETLAND, WC_MANGROVE = 10, 50, 80, 90, 95


def block_reduce(a: np.ndarray, factor: int, func=np.mean) -> np.ndarray:
    """Shrink a 2-D array by `factor` in each direction, combining each block with `func`."""
    rows, cols = a.shape[0] // factor, a.shape[1] // factor
    blocks = a[: rows * factor, : cols * factor].reshape(rows, factor, cols, factor)
    return func(blocks, axis=(1, 3))


def ground_elevation(dem_fine: np.ndarray, factor: int) -> np.ndarray:
    """Ground height per cell from a finer surface model.

    Copernicus is a surface model: in a dense city its 30 m pixels include rooftops.
    The lowest sub-pixel in each cell is usually street or open ground, so take the minimum.
    """
    return block_reduce(dem_fine, factor, np.min)


def land_cover_fractions(wc_fine: np.ndarray, factor: int) -> dict[str, np.ndarray]:
    """Share of each cell that is built-up, trees and water (0-1)."""
    return {
        "built_fraction": block_reduce((wc_fine == WC_BUILT).astype(np.float32), factor),
        "tree_fraction": block_reduce((wc_fine == WC_TREES).astype(np.float32), factor),
        # Open water plus tidal wetland and mangrove (flooded twice a day along Mumbai's creeks)
        "water_fraction": block_reduce(
            np.isin(wc_fine, [WC_WATER, WC_WETLAND, WC_MANGROVE]).astype(np.float32), factor),
    }


def relative_elevation(elev: np.ndarray, land: np.ndarray, window_cells: int) -> np.ndarray:
    """Height relative to the average land around it (topographic position index).

    Negative = lower than the neighbourhood, i.e. a hollow where water collects. Water cells are
    left out of the average so the sea doesn't make coastal land look raised.
    """
    land_f = land.astype(np.float64)
    total = ndimage.uniform_filter(np.where(land, elev, 0.0), window_cells, mode="nearest")
    count = ndimage.uniform_filter(land_f, window_cells, mode="nearest")
    mean = np.divide(total, count, out=elev.astype(np.float64).copy(), where=count > 1e-9)
    return elev - mean


def water_proximity(elev: np.ndarray, water: np.ndarray, cell_size_m: tuple[float, float]):
    """Distance (m) to the nearest water cell, and height above that water cell.

    Height above nearest water is a cheap stand-in for HAND (height above nearest drainage):
    land only a metre or two above a nearby creek floods when the creek overflows.
    """
    if not water.any():
        inf = np.full(elev.shape, np.inf)
        return inf, inf
    dist, (ri, ci) = ndimage.distance_transform_edt(~water, sampling=cell_size_m,
                                                    return_indices=True)
    height = np.maximum(elev - elev[ri, ci], 0.0)
    return dist, height
