"""
Skeletonizer for larval instance masks.

Main entry point: skeletonize_mask(mask, labels)

For each labeled larval instance (label > 0), computes:
  - ordered skeleton coordinates (tip-to-tip, shape [N, 2])
  - arc length in pixels (float)
  - tip positions as a tuple of two (row, col) arrays

Dependencies: numpy, scipy only (no scikit-image required).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


# ---------------------------------------------------------------------------
# Zhang-Suen thinning
# ---------------------------------------------------------------------------

def _zhang_suen_step(img: NDArray[np.uint8], step: int) -> list[tuple[int, int]]:
    """
    Perform one sub-iteration of the Zhang-Suen thinning algorithm.

    Iterates over all foreground pixels and tests the four Zhang-Suen
    conditions. Pixels that satisfy all conditions are candidates for removal.

    Parameters
    ----------
    img : NDArray[np.uint8]
        2-D binary image (0 = background, 1 = foreground).
    step : int
        Sub-iteration index (1 or 2). Controls which pair of conditions
        (cond3/cond4) is applied.

    Returns
    -------
    list[tuple[int, int]]
        List of (row, col) pixel coordinates to be removed.
    """
    rows, cols = np.where(img)
    to_remove: list[tuple[int, int]] = []
    for r, c in zip(rows, cols):
        # 8-neighbors in order P2..P9 (N, NE, E, SE, S, SW, W, NW)
        p2 = img[r-1, c]   if r > 0               else 0
        p3 = img[r-1, c+1] if r > 0 and c < img.shape[1]-1 else 0
        p4 = img[r,   c+1] if c < img.shape[1]-1  else 0
        p5 = img[r+1, c+1] if r < img.shape[0]-1 and c < img.shape[1]-1 else 0
        p6 = img[r+1, c]   if r < img.shape[0]-1  else 0
        p7 = img[r+1, c-1] if r < img.shape[0]-1 and c > 0 else 0
        p8 = img[r,   c-1] if c > 0               else 0
        p9 = img[r-1, c-1] if r > 0 and c > 0     else 0

        neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
        B = sum(neighbors)
        if B < 2 or B > 6:
            continue

        # Count 0→1 transitions in the cyclic neighbor sequence
        cyclic = neighbors + [neighbors[0]]
        A = sum(1 for i in range(8) if cyclic[i] == 0 and cyclic[i+1] == 1)
        if A != 1:
            continue

        if step == 1:
            if p2 * p4 * p6 != 0:
                continue
            if p4 * p6 * p8 != 0:
                continue
        else:
            if p2 * p4 * p8 != 0:
                continue
            if p2 * p6 * p8 != 0:
                continue

        to_remove.append((r, c))
    return to_remove


def _zhang_suen(binary: NDArray) -> NDArray[np.uint8]:
    """
    Apply the reference (pixel-loop) Zhang-Suen thinning algorithm.

    Iterates sub-step 1 and sub-step 2 until no more pixels are removed.
    This is the reference implementation; prefer ``_zhang_suen_fast`` for
    performance on large arrays.

    Parameters
    ----------
    binary : NDArray
        2-D array treated as binary (any non-zero value = foreground).

    Returns
    -------
    NDArray[np.uint8]
        Thinned binary image of the same spatial shape as *binary*.
    """
    img = binary.astype(np.uint8).copy()
    img = np.pad(img, 1, mode='constant')
    changed = True
    while changed:
        rem1 = _zhang_suen_step(img, 1)
        for r, c in rem1:
            img[r, c] = 0
        rem2 = _zhang_suen_step(img, 2)
        for r, c in rem2:
            img[r, c] = 0
        changed = bool(rem1 or rem2)
    return img[1:-1, 1:-1]


# ---------------------------------------------------------------------------
# Vectorised Zhang-Suen (faster numpy implementation)
# ---------------------------------------------------------------------------

def _zhang_suen_fast(binary: NDArray) -> NDArray[np.bool_]:
    """
    Apply a vectorised Zhang-Suen thinning algorithm using numpy slicing.

    Produces the same result as ``_zhang_suen`` but avoids Python-level
    pixel loops by operating on entire 2-D slices simultaneously, making
    it substantially faster on typical ROI-sized arrays (≤ 80×80 pixels).

    The algorithm operates only on interior pixels (1-pixel border is
    excluded); border foreground pixels are therefore never thinned. This
    is acceptable for the typical use case where masks do not touch the
    array edge.

    Parameters
    ----------
    binary : NDArray
        2-D array treated as binary (any non-zero value = foreground).

    Returns
    -------
    NDArray[np.bool_]
        Boolean thinned image of the same spatial shape as *binary*.
    """
    img = binary.astype(bool).copy()
    changed = True
    while changed:
        changed = False
        for step in (1, 2):
            # Extract 8-connected neighbourhood via slicing (interior pixels)
            p  = img[1:-1, 1:-1]
            p2 = img[0:-2, 1:-1]   # N
            p3 = img[0:-2, 2:]     # NE
            p4 = img[1:-1, 2:]     # E
            p5 = img[2:,   2:]     # SE
            p6 = img[2:,   1:-1]   # S
            p7 = img[2:,   0:-2]   # SW
            p8 = img[1:-1, 0:-2]   # W
            p9 = img[0:-2, 0:-2]   # NW

            B = (p2.astype(int) + p3.astype(int) + p4.astype(int) +
                 p5.astype(int) + p6.astype(int) + p7.astype(int) +
                 p8.astype(int) + p9.astype(int))

            nb = np.stack([p2, p3, p4, p5, p6, p7, p8, p9], axis=-1).astype(int)
            nb_shift = np.roll(nb, -1, axis=-1)
            A = np.sum((nb == 0) & (nb_shift == 1), axis=-1)

            cond12 = p & (B >= 2) & (B <= 6) & (A == 1)

            if step == 1:
                cond3 = ~(p2 & p4 & p6)
                cond4 = ~(p4 & p6 & p8)
            else:
                cond3 = ~(p2 & p4 & p8)
                cond4 = ~(p2 & p6 & p8)

            remove = cond12 & cond3 & cond4
            if remove.any():
                img[1:-1, 1:-1][remove] = False
                changed = True
    return img


# ---------------------------------------------------------------------------
# Skeleton utilities
# ---------------------------------------------------------------------------

def _neighbor_count(skel: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """
    Compute the 8-connected neighbor count for every foreground pixel.

    Background pixels always receive a count of 0.

    Parameters
    ----------
    skel : NDArray[np.bool_]
        2-D binary skeleton image.

    Returns
    -------
    NDArray[np.uint8]
        Array of the same shape as *skel*; each foreground pixel holds the
        number of its foreground 8-neighbors (0–8); background pixels are 0.
    """
    from scipy.ndimage import convolve
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    counts = convolve(skel.astype(np.uint8), kernel, mode='constant', cval=0)
    return (counts * skel.astype(np.uint8)).astype(np.uint8)


def _find_endpoints(skel: NDArray[np.bool_]) -> NDArray[np.intp]:
    """
    Locate skeleton endpoint pixels (pixels with exactly one 8-neighbor).

    These correspond to the physical tips of the worm body.

    Parameters
    ----------
    skel : NDArray[np.bool_]
        2-D binary skeleton image.

    Returns
    -------
    NDArray[np.intp]
        Array of shape [E, 2] containing the (row, col) coordinates of all
        endpoint pixels. E is 0 if no endpoints are found.
    """
    counts = _neighbor_count(skel)
    return np.argwhere(counts == 1)


def _order_skeleton(
    skel: NDArray[np.bool_],
    tip0: NDArray[np.intp],
    tip1: NDArray[np.intp],
) -> NDArray[np.intp]:
    """
    Order skeleton pixels from *tip0* to *tip1* via Dijkstra's shortest path.

    A sparse weighted graph is built from the skeleton pixels: each pixel is
    a node and edges connect 8-connected pixel pairs with Euclidean weight
    (1.0 for axis-aligned, √2 for diagonal). Dijkstra's algorithm then finds
    the shortest path between the two tip nodes, and the predecessor array is
    walked back to reconstruct the ordered sequence.

    If either tip is not part of the skeleton, or no path exists between them,
    the function returns all skeleton coordinates in unordered scan order as a
    safe fallback.

    Parameters
    ----------
    skel : NDArray[np.bool_]
        2-D binary skeleton image.
    tip0 : NDArray[np.intp]
        (row, col) coordinate of the first tip (path source).
    tip1 : NDArray[np.intp]
        (row, col) coordinate of the second tip (path destination).

    Returns
    -------
    NDArray[np.intp]
        Array of shape [N, 2] containing ordered (row, col) skeleton
        coordinates from *tip0* to *tip1*.
    """
    coords = np.argwhere(skel)
    if len(coords) == 0:
        return coords

    coord_to_idx: dict[tuple[int, int], int] = {
        (int(r), int(c)): i for i, (r, c) in enumerate(coords)
    }
    n = len(coords)

    rows_list: list[int] = []
    cols_list: list[int] = []
    data_list: list[float] = []
    for i, (r, c) in enumerate(coords):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nb = (int(r) + dr, int(c) + dc)
                if nb in coord_to_idx:
                    j = coord_to_idx[nb]
                    w = float(np.sqrt(dr * dr + dc * dc))
                    rows_list.append(i)
                    cols_list.append(j)
                    data_list.append(w)

    graph = csr_matrix((data_list, (rows_list, cols_list)), shape=(n, n))

    src = coord_to_idx.get((int(tip0[0]), int(tip0[1])))
    dst = coord_to_idx.get((int(tip1[0]), int(tip1[1])))
    if src is None or dst is None:
        return coords

    _, predecessors = shortest_path(
        graph, directed=False, indices=src, return_predecessors=True
    )

    path: list[int] = []
    cur = dst
    while cur != src and cur >= 0:
        path.append(cur)
        cur = int(predecessors[cur])
    if cur < 0:
        return coords   # fallback: no path found
    path.append(src)
    path.reverse()

    return coords[path]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Type alias for a single tip: a length-2 integer array [row, col].
Tip = NDArray[np.intp]
SkeletonResult = tuple[NDArray[np.intp], float, tuple[Optional[Tip], Optional[Tip]]]


def skeletonize_instance(binary_mask: NDArray) -> SkeletonResult:
    """
    Skeletonize a single binary instance mask.

    The mask is first thinned to a 1-pixel-wide skeleton using the vectorised
    Zhang-Suen algorithm. Endpoint pixels (those with exactly one 8-connected
    skeleton neighbor) are identified as the worm's body tips. The skeleton is
    then ordered from one tip to the other via Dijkstra's shortest path so
    that successive coordinates are spatially contiguous.

    Edge cases
    ----------
    - Empty mask → returns empty coords, 0.0 arc length, (None, None) tips.
    - Single endpoint (e.g. a near-loop) → the second tip is chosen as the
      skeleton pixel farthest from the first tip.
    - No endpoints (closed loop) → two mutually farthest pixels are used.

    Parameters
    ----------
    binary_mask : NDArray
        2-D array of any numeric dtype; treated as binary (non-zero = foreground).
        Typically shape (H, W) with H, W ≤ 80 for a single ROI.

    Returns
    -------
    ordered_coords : NDArray[np.intp], shape [N, 2]
        Ordered (row, col) skeleton pixel coordinates from tip0 to tip1.
        N = 0 if the mask is empty.
    arc_length : float
        Cumulative Euclidean distance along the ordered skeleton in pixels.
    tips : tuple[Optional[Tip], Optional[Tip]]
        Pair of (row, col) arrays identifying the two body-tip pixels.
        Both elements are ``None`` when the mask is empty.
    """
    skel = _zhang_suen_fast(binary_mask > 0)
    if not skel.any():
        return np.empty((0, 2), dtype=np.intp), 0.0, (None, None)

    endpoints = _find_endpoints(skel)

    if len(endpoints) >= 2:
        tip0, tip1 = endpoints[0], endpoints[-1]
    elif len(endpoints) == 1:
        tip0 = endpoints[0]
        coords = np.argwhere(skel)
        dists = np.linalg.norm(coords - tip0, axis=1)
        tip1 = coords[np.argmax(dists)]
    else:
        coords = np.argwhere(skel)
        tip0 = coords[0]
        dists = np.linalg.norm(coords - tip0, axis=1)
        tip1 = coords[np.argmax(dists)]

    ordered = _order_skeleton(skel, tip0, tip1)

    if len(ordered) > 1:
        deltas = np.diff(ordered, axis=0).astype(float)
        arc_length = float(np.sum(np.linalg.norm(deltas, axis=1)))
    else:
        arc_length = 0.0

    tips: tuple[Optional[Tip], Optional[Tip]] = (
        (ordered[0], ordered[-1]) if len(ordered) >= 2 else (tip0, tip1)
    )
    return ordered, arc_length, tips


def skeletonize_mask(
    mask: NDArray,
    labels: NDArray[np.intp],
) -> dict[int, dict]:
    """
    Skeletonize all larval instances present in a mask/labels frame pair.

    Iterates over every unique non-zero label in *labels*, restricts *mask*
    to that instance, and calls ``skeletonize_instance`` on the result.

    Parameters
    ----------
    mask : NDArray
        2-D array of any numeric dtype; binary segmentation for the frame
        (non-zero = foreground). Shape (H, W).
    labels : NDArray[np.intp]
        2-D integer array of the same shape as *mask*. Each unique non-zero
        value identifies a distinct larval instance (embryos are typically
        label 1, larvae label 2 in the project schema, but any positive
        integer is accepted).

    Returns
    -------
    dict[int, dict]
        Dictionary keyed by label value (int). Each value is a dict with:

        ``'coords'`` : NDArray[np.intp], shape [N, 2]
            Ordered (row, col) skeleton pixel coordinates, tip-to-tip.
        ``'arc_length'`` : float
            Cumulative arc length of the skeleton in pixels.
        ``'tips'`` : tuple[Optional[Tip], Optional[Tip]]
            Pair of (row, col) arrays for the two body-tip pixels, or
            ``(None, None)`` if the instance mask was empty.
    """
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels > 0]

    results: dict[int, dict] = {}
    for lbl in unique_labels:
        instance_mask = (labels == lbl) & (mask > 0)
        coords, arc_length, tips = skeletonize_instance(instance_mask)
        results[int(lbl)] = {
            'coords': coords,
            'arc_length': arc_length,
            'tips': tips,
        }
    return results
