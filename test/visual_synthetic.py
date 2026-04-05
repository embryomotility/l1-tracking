"""
Visual validation script: synthetic 10-larva tracking over 100 frames.

Generates synthetic binary masks (filled ellipses on a 500x500 arena),
runs DetectionParser + Tracker, then renders an annotated movie.

Each frame shows:
  - Grayscale arena with larva masks (white blobs)
  - Tracked positions as filled circles (color = tracker ID, consistent across frames)
  - Skeleton overlaid as a colored polyline
  - Ground-truth centroid as a white '+' marker
  - Short centroid tail (last TAIL_LEN frames) per track
  - Frame counter and active-track count in the title

Output
------
    validation/synthetic_tracking.mp4   (primary, requires ffmpeg)
    validation/synthetic_tracking.gif   (fallback if ffmpeg unavailable)

Usage
-----
    source ~/.venv/embryomotility/bin/activate
    python test/visual_synthetic.py [--output validation/synthetic_tracking.mp4]
"""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path
from collections import defaultdict, deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm

from tracking.tracker import DetectionParser, Tracker


# ---------------------------------------------------------------------------
# Parameters (must match test_tracker_integration.py)
# ---------------------------------------------------------------------------

N_LARVAE: int = 10
N_FRAMES: int = 100
ARENA_SIZE: int = 500
SEMI_MAJOR: int = 8
SEMI_MINOR: int = 3
STEP_STD: float = 3.0
MIN_SEP: float = 40.0
SEED: int = 42
TAIL_LEN: int = 15       # number of past frames shown as tail
FPS: int = 10            # output movie frame rate


# ---------------------------------------------------------------------------
# Synthetic data generation (duplicated from integration test for independence)
# ---------------------------------------------------------------------------

def _place_initial_positions(rng: np.random.Generator) -> np.ndarray:
    """
    Sample N_LARVAE non-overlapping initial positions in the arena.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded generator.

    Returns
    -------
    np.ndarray
        Shape (N_LARVAE, 2) float64 — (cx, cy) per larva.
    """
    positions: list[np.ndarray] = []
    margin = 50
    while len(positions) < N_LARVAE:
        pos = rng.uniform(margin, ARENA_SIZE - margin, 2)
        if all(float(np.linalg.norm(pos - p)) >= MIN_SEP for p in positions):
            positions.append(pos)
    return np.array(positions)


def _draw_ellipse(
    mask: np.ndarray,
    labels: np.ndarray,
    cx: float,
    cy: float,
    angle: float,
    label: int,
) -> None:
    """
    Paint a filled rotated ellipse onto *mask* and *labels* in-place.

    Parameters
    ----------
    mask : np.ndarray
        2-D uint8 canvas (modified in place).
    labels : np.ndarray
        2-D intp canvas (modified in place).
    cx : float
        Ellipse centre column.
    cy : float
        Ellipse centre row.
    angle : float
        Long-axis rotation angle in radians.
    label : int
        Value written inside the ellipse in *labels*.
    """
    H, W = mask.shape
    pad = SEMI_MAJOR + 2
    rmin = max(0, int(cy) - pad)
    rmax = min(H, int(cy) + pad + 1)
    cmin = max(0, int(cx) - pad)
    cmax = min(W, int(cx) + pad + 1)

    rows = np.arange(rmin, rmax, dtype=np.float64)
    cols = np.arange(cmin, cmax, dtype=np.float64)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")

    dy = rr - cy
    dx = cc - cx
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    x_rot = dx * cos_a + dy * sin_a
    y_rot = -dx * sin_a + dy * cos_a

    inside = (x_rot / SEMI_MAJOR) ** 2 + (y_rot / SEMI_MINOR) ** 2 <= 1.0
    mask[rmin:rmax, cmin:cmax][inside] = 1
    labels[rmin:rmax, cmin:cmax][inside] = label


def generate_synthetic_data(seed: int = SEED) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Generate ground-truth trajectories, per-frame (mask, labels), and larva angles.

    Parameters
    ----------
    seed : int
        Random seed.

    Returns
    -------
    gt_trajectories : np.ndarray
        Shape (N_FRAMES, N_LARVAE, 2) — (cx, cy) per frame per larva.
    frames : list of (mask, labels) tuples
        Per-frame binary mask and label arrays.
    angles : np.ndarray
        Shape (N_LARVAE,) — fixed long-axis angle per larva (radians).
    """
    rng = np.random.default_rng(seed)
    positions = _place_initial_positions(rng)
    angles = rng.uniform(0, np.pi, N_LARVAE)

    gt_trajectories = np.zeros((N_FRAMES, N_LARVAE, 2), dtype=np.float64)
    gt_trajectories[0] = positions.copy()

    for f in range(1, N_FRAMES):
        step = rng.normal(0, STEP_STD, (N_LARVAE, 2))
        positions = positions + step
        positions = np.clip(positions, SEMI_MAJOR + 5, ARENA_SIZE - SEMI_MAJOR - 5)
        gt_trajectories[f] = positions.copy()

    frames: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(N_FRAMES):
        mask = np.zeros((ARENA_SIZE, ARENA_SIZE), dtype=np.uint8)
        labels = np.zeros((ARENA_SIZE, ARENA_SIZE), dtype=np.intp)
        for i in range(N_LARVAE):
            cx, cy = gt_trajectories[f, i]
            _draw_ellipse(mask, labels, cx, cy, angles[i], label=i + 1)
        frames.append((mask, labels))

    return gt_trajectories, frames, angles


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    frames: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[list[dict]], list[list[dict]]]:
    """
    Feed per-frame data through DetectionParser and Tracker.

    Parameters
    ----------
    frames : list of (mask, labels) tuples
        Synthetic frame data.

    Returns
    -------
    all_traj : list of list[dict]
        Trajectory rows per frame.
    all_occ : list of list[dict]
        Occlusion event rows per frame.
    """
    parser = DetectionParser(larva_label=None)
    tracker = Tracker(max_dist=50.0, max_missed=5)

    all_traj: list[list[dict]] = []
    all_occ: list[list[dict]] = []

    for f, (mask, labels) in enumerate(frames):
        detections = parser.parse_frame(mask, labels)
        traj, occ = tracker.update(f, detections)
        all_traj.append(traj)
        all_occ.append(occ)

    return all_traj, all_occ


# ---------------------------------------------------------------------------
# Colour mapping
# ---------------------------------------------------------------------------

def _build_color_map(all_traj: list[list[dict]]) -> dict[int, tuple[float, float, float]]:
    """
    Assign a distinct RGB colour to each unique tracker ID.

    Parameters
    ----------
    all_traj : list of list[dict]
        All trajectory rows from the pipeline.

    Returns
    -------
    dict[int, tuple[float, float, float]]
        Maps tracker_id → (R, G, B) in [0, 1].
    """
    all_ids = sorted({row["track_id"] for rows in all_traj for row in rows})
    cmap = matplotlib.colormaps.get_cmap("tab20").resampled(max(len(all_ids), 1))
    return {tid: cmap(i)[:3] for i, tid in enumerate(all_ids)}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_movie(
    gt_trajectories: np.ndarray,
    frames: list[tuple[np.ndarray, np.ndarray]],
    all_traj: list[list[dict]],
    all_occ: list[list[dict]],
    output_path: Path,
) -> None:
    """
    Render and save an annotated tracking movie.

    Each frame shows the binary arena, per-track coloured dots, skeleton
    polylines, ground-truth '+' markers, and centroid tails.

    Parameters
    ----------
    gt_trajectories : np.ndarray
        Shape (N_FRAMES, N_LARVAE, 2) ground-truth positions.
    frames : list of (mask, labels)
        Raw per-frame data.
    all_traj : list of list[dict]
        Tracker output per frame.
    all_occ : list of list[dict]
        Occlusion events per frame (used for title annotation).
    output_path : Path
        Destination file (.mp4 or .gif).
    """
    color_map = _build_color_map(all_traj)

    # Per-track centroid tail (deque of (cx, cy))
    tails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TAIL_LEN))

    fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
    ax.set_xlim(0, ARENA_SIZE)
    ax.set_ylim(ARENA_SIZE, 0)   # row 0 at top
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0)

    # Pre-render: collect per-frame skeleton dicts from the detection parser
    # so we can overlay them in the movie
    parser = DetectionParser(larva_label=None)
    all_detections: list[list[dict]] = []
    for mask, labels in frames:
        all_detections.append(parser.parse_frame(mask, labels))

    def _make_frame(f: int) -> None:
        ax.cla()
        ax.set_xlim(0, ARENA_SIZE)
        ax.set_ylim(ARENA_SIZE, 0)
        ax.set_aspect("equal")
        ax.axis("off")

        # Arena + binary mask (dim grey blobs)
        mask, _ = frames[f]
        ax.imshow(mask, cmap="gray", vmin=0, vmax=1,
                  extent=[0, ARENA_SIZE, ARENA_SIZE, 0], origin="upper", alpha=0.35)

        # Ground-truth positions
        for i in range(N_LARVAE):
            gx, gy = gt_trajectories[f, i]
            ax.plot(gx, gy, "+", color="white", ms=6, mew=1.2, zorder=3)

        # Tracker output
        traj_rows = all_traj[f]
        active_ids = {row["track_id"] for row in traj_rows}

        # Update tails
        for row in traj_rows:
            tails[row["track_id"]].append((row["cx"], row["cy"]))

        # Draw tails
        for tid, tail in tails.items():
            if tid not in active_ids:
                continue
            col = color_map.get(tid, (1, 1, 1))
            if len(tail) > 1:
                tail_arr = np.array(tail)
                n = len(tail_arr)
                for k in range(n - 1):
                    alpha = (k + 1) / n * 0.6
                    ax.plot(
                        tail_arr[k:k+2, 0], tail_arr[k:k+2, 1],
                        "-", color=col, alpha=alpha, lw=1.0, zorder=4,
                    )

        # Draw tracker dots + skeleton
        det_by_label = {det["label"]: det for det in all_detections[f]}
        for row in traj_rows:
            tid = row["track_id"]
            col = color_map.get(tid, (1, 1, 1))
            cx, cy = row["cx"], row["cy"]

            # Tracker centroid dot
            ax.plot(cx, cy, "o", color=col, ms=5, zorder=5)

            # Tracker ID label
            ax.text(cx + 5, cy - 5, str(tid), color=col,
                    fontsize=5, zorder=6, va="bottom")

        # Draw skeletons (from raw detections, keyed by GT label)
        for det in all_detections[f]:
            skel = det["skeleton"]  # shape [N, 2] in (row, col)
            if skel.shape[0] > 1:
                ax.plot(skel[:, 1], skel[:, 0],
                        "-", color="cyan", lw=0.8, alpha=0.7, zorder=4)

        # Occlusion events
        occ_events = all_occ[f]
        occ_str = f"  occ:{len(occ_events)}" if occ_events else ""
        ax.set_title(
            f"Frame {f:03d}/{N_FRAMES}  active={len(traj_rows)}{occ_str}",
            color="black", fontsize=8, pad=2,
        )

    # Determine writer
    suffix = output_path.suffix.lower()
    use_gif = suffix == ".gif" or not _ffmpeg_available()

    if use_gif and suffix != ".gif":
        output_path = output_path.with_suffix(".gif")

    print(f"Rendering {N_FRAMES} frames -> {output_path} ...")

    if use_gif:
        import imageio
        writer_frames: list[np.ndarray] = []
        for f in range(N_FRAMES):
            _make_frame(f)
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            writer_frames.append(buf)
            if (f + 1) % 10 == 0:
                print(f"  {f+1}/{N_FRAMES}")
        imageio.mimwrite(str(output_path), writer_frames, fps=FPS)
    else:
        writer = animation.FFMpegWriter(fps=FPS, bitrate=1200)
        with writer.saving(fig, str(output_path), dpi=100):
            for f in range(N_FRAMES):
                _make_frame(f)
                writer.grab_frame()
                if (f + 1) % 10 == 0:
                    print(f"  {f+1}/{N_FRAMES}")

    plt.close(fig)
    print(f"Saved: {output_path}")


def _ffmpeg_available() -> bool:
    """
    Return True if the ffmpeg binary is accessible on PATH.

    Returns
    -------
    bool
    """
    import shutil
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments, run pipeline, render movie."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic larva tracking movie."
    )
    parser.add_argument(
        "--output",
        default="validation/synthetic_tracking.mp4",
        help="Output path (default: validation/synthetic_tracking.mp4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Random seed (default: {SEED})",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating synthetic data: {N_LARVAE} larvae, {N_FRAMES} frames ...")
    gt_trajectories, frames, angles = generate_synthetic_data(seed=args.seed)

    print("Running tracking pipeline ...")
    all_traj, all_occ = run_pipeline(frames)

    total_occ = sum(len(o) for o in all_occ)
    unique_ids = {row["track_id"] for rows in all_traj for row in rows}
    print(f"  Unique tracker IDs: {sorted(unique_ids)}")
    print(f"  Total occlusion events: {total_occ}")

    render_movie(gt_trajectories, frames, all_traj, all_occ, output_path)


if __name__ == "__main__":
    main()
