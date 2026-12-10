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


def drainage(elev: np.ndarray, outlets: np.ndarray, streams: np.ndarray,
             cell_size_m: tuple[float, float], stream_area_km2: float = 1.0) -> dict[str, np.ndarray]:
    """Route water over the terrain (priority-flood) and measure each cell against its drainage.

    Water is released from the outlets (sea, lakes, creeks) and the land is "flooded" upwards in
    order of height, so every cell learns the downhill path by which it drains. From that:

    - sink_depth_m: how deep water would stand before spilling out (closed low spots, saucers)
    - drainage_area_km2: area draining through the cell
    - height_above_water_m: height above the stream it drains into, along the flow path (HAND)
    - water_distance_m: distance along that path to the stream

    Streams are the outlets, the mapped rivers/drains in `streams`, and any cell draining at least
    `stream_area_km2`. Cells on the grid edge that drain off the map have no known stream:
    their HAND and distance are inf.
    """
    import heapq

    rows, cols = elev.shape
    n = rows * cols
    z = elev.ravel().tolist()
    outlet = outlets.ravel()
    level = [0.0] * n
    parent = [-1] * n
    visited = bytearray(n)
    order = []
    heap = []
    counter = 0

    edge = np.zeros(elev.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    for i in np.flatnonzero(outlet | edge.ravel()).tolist():
        visited[i] = 1
        level[i] = z[i]
        heap.append((z[i], counter, i))
        counter += 1
    heapq.heapify(heap)

    dy, dx = cell_size_m
    diag = (dy * dy + dx * dx) ** 0.5
    nbrs = [(-1, -1, diag), (-1, 0, dy), (-1, 1, diag), (0, -1, dx),
            (0, 1, dx), (1, -1, diag), (1, 0, dy), (1, 1, diag)]
    step = [0.0] * n
    while heap:
        lv, _, i = heapq.heappop(heap)
        order.append(i)
        r, c = divmod(i, cols)
        for drow, dcol, d in nbrs:
            rr, cc = r + drow, c + dcol
            if 0 <= rr < rows and 0 <= cc < cols:
                j = rr * cols + cc
                if not visited[j]:
                    visited[j] = 1
                    lj = z[j] if z[j] > lv else lv
                    level[j] = lj
                    parent[j] = i
                    step[j] = d
                    heapq.heappush(heap, (lj, counter, j))
                    counter += 1

    cell_km2 = dy * dx / 1e6
    acc = [cell_km2] * n
    for i in reversed(order):
        p = parent[i]
        if p >= 0:
            acc[p] += acc[i]

    is_stream = (outlet | streams.ravel() | (np.array(acc) >= stream_area_km2)).tolist()
    target = [-1] * n
    dist = [float("inf")] * n
    for i in order:
        if is_stream[i]:
            target[i], dist[i] = i, 0.0
        elif parent[i] >= 0 and target[parent[i]] >= 0:
            target[i], dist[i] = target[parent[i]], dist[parent[i]] + step[i]

    t = np.array(target)
    zf = elev.ravel().astype(np.float64)
    hand = np.full(n, np.inf)
    ok = t >= 0
    hand[ok] = np.maximum(zf[ok] - zf[t[ok]], 0.0)
    shape = elev.shape
    return {
        "sink_depth_m": (np.array(level) - zf).reshape(shape),
        "drainage_area_km2": np.array(acc).reshape(shape),
        "height_above_water_m": hand.reshape(shape),
        "water_distance_m": np.array(dist).reshape(shape),
    }
