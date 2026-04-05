"""
Visual test for the skeletonizer module.

Generates 8–12 randomly distributed and oriented thin rectangles (worm-like
objects) on a 2000×2000 canvas, then applies ``skeletonize_mask`` and
displays the original mask alongside the skeletonized result in a side-by-side
figure. Repeats five times with independent random draws.

Run
---
    python tracking/skeletonizer/test.py
"""

from __future__ import annotations

import sys
import os

# Allow running from the repo root or from within the package directory.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from numpy.typing import NDArray

from tracking.skeletonizer import skeletonize_mask
from tracking import path_validation_skeletons


# ---------------------------------------------------------------------------
# Rectangle drawing helper
# ---------------------------------------------------------------------------

def _draw_rotated_rectangle(
    canvas: NDArray[np.uint8],
    label_canvas: NDArray[np.int32],
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    angle_rad: float,
    label: int,
) -> None:
    """
    Paint a filled, rotated rectangle onto *canvas* and *label_canvas*.

    The rectangle is centred at (cx, cy) with half-extents (half_w, half_h)
    (in pixel units) and rotated by *angle_rad* counter-clockwise. Every
    pixel whose centre falls inside the rectangle is set to 1 in *canvas*
    and to *label* in *label_canvas*.

    Parameters
    ----------
    canvas : NDArray[np.uint8]
        2-D binary mask array to paint onto (modified in place).
    label_canvas : NDArray[np.int32]
        2-D label array parallel to *canvas* (modified in place).
    cx, cy : float
        Centre of the rectangle in (column, row) pixel coordinates.
    half_w : float
        Half of the rectangle width along the major axis (pixels).
    half_h : float
        Half of the rectangle width along the minor axis (pixels).
    angle_rad : float
        Rotation angle in radians (counter-clockwise from x-axis).
    label : int
        Integer label written into *label_canvas* for this instance.
    """
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    H, W = canvas.shape
    # Bounding box to limit iteration
    r_extent = int(np.ceil(np.sqrt(half_w**2 + half_h**2))) + 2
    r0 = max(0, int(cy) - r_extent)
    r1 = min(H, int(cy) + r_extent + 1)
    c0 = max(0, int(cx) - r_extent)
    c1 = min(W, int(cx) + r_extent + 1)

    rows = np.arange(r0, r1)
    cols = np.arange(c0, c1)
    cc, rr = np.meshgrid(cols, rows)  # (r1-r0, c1-c0)

    # Rotate pixel coords into the rectangle's local frame
    dx = cc - cx
    dy = rr - cy
    local_x = dx * cos_a + dy * sin_a
    local_y = -dx * sin_a + dy * cos_a

    inside = (np.abs(local_x) <= half_w) & (np.abs(local_y) <= half_h)
    canvas[r0:r1, c0:c1][inside] = 1
    label_canvas[r0:r1, c0:c1][inside] = label


def _generate_frame(
    rng: np.random.Generator,
    canvas_size: int = 2000,
    roi_size: int = 80,
    n_min: int = 8,
    n_max: int = 12,
) -> tuple[NDArray[np.uint8], NDArray[np.int32]]:
    """
    Generate a canvas with 8–12 randomly placed and oriented rectangles.

    Each rectangle fits within an *roi_size* × *roi_size* bounding box and has
    dimensions that approximate an L1 larva (long and thin). Rectangles are
    guaranteed not to overlap each other by maintaining a minimum centre
    separation of *roi_size* pixels.

    Parameters
    ----------
    rng : np.random.Generator
        NumPy random generator (for reproducibility / seeding).
    canvas_size : int
        Side length of the square canvas (pixels).
    roi_size : int
        Maximum extent for each rectangle's bounding box (pixels).
    n_min, n_max : int
        Inclusive bounds on the number of rectangles to place.

    Returns
    -------
    mask : NDArray[np.uint8]
        2-D binary mask; 1 where any rectangle was drawn, 0 elsewhere.
    labels : NDArray[np.int32]
        2-D label map; pixel value equals the rectangle's 1-based index.
    """
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    labels = np.zeros((canvas_size, canvas_size), dtype=np.int32)

    n_rects = rng.integers(n_min, n_max + 1)
    margin = roi_size // 2 + 2
    placed_centres: list[tuple[float, float]] = []
    max_attempts = 500
    placed = 0

    for _ in range(max_attempts):
        if placed >= n_rects:
            break

        cx = rng.uniform(margin, canvas_size - margin)
        cy = rng.uniform(margin, canvas_size - margin)

        # Reject if too close to an already-placed rectangle
        too_close = any(
            np.hypot(cx - ox, cy - oy) < roi_size
            for ox, oy in placed_centres
        )
        if too_close:
            continue

        # Worm-like dimensions: long axis 30–60 px, short axis 3–8 px
        half_w = rng.uniform(15, 30)  # half of long axis
        half_h = rng.uniform(1.5, 4)  # half of short axis
        angle = rng.uniform(0, np.pi)

        placed += 1
        _draw_rotated_rectangle(mask, labels, cx, cy, half_w, half_h, angle, placed)
        placed_centres.append((cx, cy))

    return mask, labels


# ---------------------------------------------------------------------------
# Main test loop
# ---------------------------------------------------------------------------

def main(dir_data: str | os.PathLike = ".") -> None:
    """
    Run 5 independent visual tests of the skeletonizer.

    For each trial a new random canvas is generated, the skeletonizer is
    applied, and a side-by-side figure (original | skeletonized) is shown.
    Output PNGs are written to the ``validation/skeletons/`` directory
    relative to *dir_data*.

    Parameters
    ----------
    dir_data : str or path-like
        Data root directory under which ``validation/skeletons/`` will be
        created. Defaults to the current working directory.
    """
    rng = np.random.default_rng(seed=42)

    for trial in range(1, 6):
        mask, labels = _generate_frame(rng)

        # Run skeletonizer
        results = skeletonize_mask(mask, labels.astype(np.intp))

        # Build a skeleton overlay image (same shape as mask)
        skel_img = np.zeros_like(mask, dtype=np.uint8)
        tip_positions: list[tuple[NDArray, NDArray]] = []
        for lbl, info in results.items():
            coords = info["coords"]
            if len(coords) > 0:
                skel_img[coords[:, 0], coords[:, 1]] = 1
            tip0, tip1 = info["tips"]
            if tip0 is not None and tip1 is not None:
                tip_positions.append((tip0, tip1))

        # Side-by-side plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        fig.suptitle(f"Trial {trial} — {len(results)} rectangles", fontsize=14)

        axes[0].imshow(mask, cmap="gray", origin="upper", interpolation="nearest")
        axes[0].set_title("Original mask")
        axes[0].axis("off")

        axes[1].imshow(mask, cmap="gray", origin="upper", interpolation="nearest",
                       alpha=0.4)
        axes[1].imshow(
            np.ma.masked_where(skel_img == 0, skel_img),
            cmap="autumn", origin="upper", interpolation="nearest", vmin=0, vmax=1,
        )
        for tip0, tip1 in tip_positions:
            axes[1].plot(tip0[1], tip0[0], "b.", markersize=4)
            axes[1].plot(tip1[1], tip1[0], "c.", markersize=4)
        axes[1].set_title("Skeletonized (orange) + tips (blue/cyan)")
        axes[1].axis("off")

        patch_skel = mpatches.Patch(color="orange", label="skeleton")
        patch_t0 = mpatches.Patch(color="blue", label="tip 0")
        patch_t1 = mpatches.Patch(color="cyan", label="tip 1")
        axes[1].legend(handles=[patch_skel, patch_t0, patch_t1],
                       loc="lower right", fontsize=8)

        out_path = path_validation_skeletons(trial, dir_data)
        plt.tight_layout()
        plt.savefig(out_path, dpi=100)
        print(f"Trial {trial}: {len(results)} instances skeletonized — saved {out_path}")
        plt.show()


if __name__ == "__main__":
    main()
