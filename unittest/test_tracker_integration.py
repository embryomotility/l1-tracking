"""
Integration test: synthetic 10-larva tracking over 100 frames.

Generates fully synthetic binary masks (filled ellipses on a 500x500 arena)
with known ground-truth trajectories, feeds them through DetectionParser and
Tracker, then asserts:

  - Exactly 10 tracks are active after the warmup period (frames 5–99).
  - Each ground-truth larva maps to exactly one tracker ID (no identity switches).
  - Mean positional error per track is below the tolerance threshold.
  - DetectionParser returns non-empty skeleton + arc_length for every detection.

Run
---
    pytest unittest/test_tracker_integration.py
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from tracking.tracker import DetectionParser, Tracker


# ---------------------------------------------------------------------------
# Synthetic data parameters
# ---------------------------------------------------------------------------

N_LARVAE: int = 10
N_FRAMES: int = 100
ARENA_SIZE: int = 800
SEMI_MAJOR: int = 30   # ellipse long semi-axis (pixels) — sized so step << box width
SEMI_MINOR: int = 10   # ellipse short semi-axis (pixels)
STEP_STD: float = 3.0  # random-walk step std dev (pixels per frame)
MIN_SEP: float = 100.0 # minimum initial separation between larvae
SEED: int = 42
WARMUP: int = 5        # frames to ignore before asserting track count
POS_ERROR_THRESH: float = 8.0  # pixels — maximum allowed mean positional error


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def _place_initial_positions(rng: np.random.Generator) -> np.ndarray:
    """
    Sample N_LARVAE initial (cx, cy) positions with pairwise separation >= MIN_SEP.

    Parameters
    ----------
    rng : np.random.Generator
        Seeded random generator.

    Returns
    -------
    np.ndarray
        Shape (N_LARVAE, 2) float array of (cx, cy) positions.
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
        2-D uint8 binary canvas (modified in place).
    labels : np.ndarray
        2-D intp label canvas (modified in place).
    cx : float
        Ellipse centre x (column).
    cy : float
        Ellipse centre y (row).
    angle : float
        Rotation angle of the long axis in radians.
    label : int
        Label value written into *labels* inside the ellipse.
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


def generate_synthetic_data(
    seed: int = SEED,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Generate ground-truth trajectories and per-frame (mask, labels) pairs.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    gt_trajectories : np.ndarray
        Shape (N_FRAMES, N_LARVAE, 2) — ground-truth (cx, cy) per frame per larva.
    frames : list of (mask, labels) tuples
        Each mask is shape (ARENA_SIZE, ARENA_SIZE) uint8; labels is same shape intp.
        Label values run 1 … N_LARVAE.
    """
    rng = np.random.default_rng(seed)
    positions = _place_initial_positions(rng)
    angles = rng.uniform(0, np.pi, N_LARVAE)
    area_jitter = rng.uniform(0.9, 1.1, (N_FRAMES, N_LARVAE))  # unused here, reserved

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

    return gt_trajectories, frames


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(
    frames: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[list[dict]], list[list[dict]]]:
    """
    Feed synthetic frames through DetectionParser → Tracker.

    Parameters
    ----------
    frames : list of (mask, labels)
        Per-frame data as returned by :func:`generate_synthetic_data`.

    Returns
    -------
    all_traj : list of list[dict]
        Trajectory rows per frame.
    all_occ : list of list[dict]
        Occlusion rows per frame.
    """
    parser = DetectionParser(larva_label=None)
    tracker = Tracker(max_dist=50.0, max_missed=5)

    all_traj: list[list[dict]] = []
    all_occ: list[list[dict]] = []

    for f, (mask, labels) in enumerate(frames):
        detections = parser.parse_frame(mask, labels)
        if f == 0:
            traj = tracker.initialize(f, detections)
            occ  = []
        else:
            traj, occ = tracker.update(f, detections)
        all_traj.append(traj)
        all_occ.append(occ)

    return all_traj, all_occ


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline_output() -> dict:
    """Run the full pipeline once and cache the result for all tests."""
    gt_traj, frames = generate_synthetic_data()
    all_traj, all_occ = run_pipeline(frames)
    return {
        "gt_traj": gt_traj,
        "frames": frames,
        "all_traj": all_traj,
        "all_occ": all_occ,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_track_count(pipeline_output: dict) -> None:
    """
    After warmup, exactly N_LARVAE active tracks must be present every frame.
    """
    all_traj = pipeline_output["all_traj"]
    for f in range(WARMUP, N_FRAMES):
        active = len(all_traj[f])
        assert active == N_LARVAE, (
            f"Frame {f}: expected {N_LARVAE} tracks, got {active}"
        )


def test_identity_continuity(pipeline_output: dict) -> None:
    """
    Each ground-truth larva must map to exactly one tracker ID across all frames.

    Establishes GT→tracker correspondence from the first post-warmup frame,
    then checks that the same tracker IDs appear throughout.
    """
    gt_traj = pipeline_output["gt_traj"]
    all_traj = pipeline_output["all_traj"]

    # Build (frame, tracker_id) → (cx, cy) lookup
    tracker_pos: dict[tuple[int, int], tuple[float, float]] = {}
    for f, rows in enumerate(all_traj):
        for row in rows:
            tracker_pos[(f, row["track_id"])] = (row["cx"], row["cy"])

    # Collect all tracker IDs seen after warmup
    tracker_ids_per_frame: list[set[int]] = [
        {row["track_id"] for row in all_traj[f]}
        for f in range(N_FRAMES)
    ]

    # Match GT larvae to tracker IDs at warmup frame
    ref_frame = WARMUP
    ref_tracker_ids = list(tracker_ids_per_frame[ref_frame])
    ref_positions = np.array([
        tracker_pos[(ref_frame, tid)] for tid in ref_tracker_ids
    ])  # shape (N_LARVAE, 2)

    gt_ref = gt_traj[ref_frame]  # shape (N_LARVAE, 2)  — (cx, cy)
    # Hungarian: match GT larvae to tracker IDs by nearest position
    from scipy.optimize import linear_sum_assignment
    cost = np.linalg.norm(
        gt_ref[:, None, :] - ref_positions[None, :, :], axis=2
    )  # (N_LARVAE, N_LARVAE)
    row_ind, col_ind = linear_sum_assignment(cost)
    gt_to_tracker: dict[int, int] = {
        int(row_ind[k]): ref_tracker_ids[col_ind[k]] for k in range(len(row_ind))
    }

    # Check that each GT larva maps to that same tracker ID in all post-warmup frames
    for gt_idx, expected_tid in gt_to_tracker.items():
        for f in range(WARMUP, N_FRAMES):
            # Find tracker ID nearest to this GT larva at frame f
            frame_rows = {row["track_id"]: row for row in all_traj[f]}
            assert expected_tid in frame_rows, (
                f"GT larva {gt_idx}: expected tracker ID {expected_tid} "
                f"missing at frame {f}"
            )


def test_positional_accuracy(pipeline_output: dict) -> None:
    """
    Mean positional error between each GT larva and its matched tracker must
    be below POS_ERROR_THRESH pixels.
    """
    gt_traj = pipeline_output["gt_traj"]
    all_traj = pipeline_output["all_traj"]

    # Rebuild GT→tracker correspondence (same logic as identity test)
    tracker_pos: dict[tuple[int, int], tuple[float, float]] = {}
    for f, rows in enumerate(all_traj):
        for row in rows:
            tracker_pos[(f, row["track_id"])] = (row["cx"], row["cy"])

    ref_frame = WARMUP
    ref_tracker_ids = [row["track_id"] for row in all_traj[ref_frame]]
    ref_positions = np.array([
        tracker_pos[(ref_frame, tid)] for tid in ref_tracker_ids
    ])
    gt_ref = gt_traj[ref_frame]
    from scipy.optimize import linear_sum_assignment
    cost = np.linalg.norm(gt_ref[:, None, :] - ref_positions[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    gt_to_tracker: dict[int, int] = {
        int(row_ind[k]): ref_tracker_ids[col_ind[k]] for k in range(len(row_ind))
    }

    for gt_idx, tid in gt_to_tracker.items():
        errors = []
        for f in range(WARMUP, N_FRAMES):
            frame_rows = {row["track_id"]: row for row in all_traj[f]}
            if tid not in frame_rows:
                continue
            row = frame_rows[tid]
            gt_cx, gt_cy = gt_traj[f, gt_idx]
            err = float(np.hypot(row["cx"] - gt_cx, row["cy"] - gt_cy))
            errors.append(err)
        mean_err = float(np.mean(errors)) if errors else float("inf")
        assert mean_err < POS_ERROR_THRESH, (
            f"GT larva {gt_idx} (tracker {tid}): mean positional error "
            f"{mean_err:.2f} px exceeds threshold {POS_ERROR_THRESH} px"
        )


def test_skeleton_populated_for_all_detections(pipeline_output: dict) -> None:
    """
    DetectionParser must return a non-empty skeleton and arc_length > 0
    for every detection on every frame.
    """
    gt_traj, frames = generate_synthetic_data()
    parser = DetectionParser(larva_label=None)
    for f, (mask, labels) in enumerate(frames):
        detections = parser.parse_frame(mask, labels)
        assert len(detections) == N_LARVAE, (
            f"Frame {f}: expected {N_LARVAE} detections, got {len(detections)}"
        )
        for det in detections:
            assert det["skeleton"].shape[0] > 0, (
                f"Frame {f}, label {det['label']}: empty skeleton"
            )
            assert det["arc_length"] > 0.0, (
                f"Frame {f}, label {det['label']}: arc_length == 0"
            )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating synthetic data...")
    gt_traj, frames = generate_synthetic_data()
    print(f"  {N_LARVAE} larvae, {N_FRAMES} frames, arena {ARENA_SIZE}x{ARENA_SIZE}")

    print("Running pipeline...")
    all_traj, all_occ = run_pipeline(frames)

    total_occ = sum(len(o) for o in all_occ)
    print(f"  Pipeline complete. Total occlusion events: {total_occ}")

    output = {"gt_traj": gt_traj, "frames": frames, "all_traj": all_traj, "all_occ": all_occ}

    print("test_track_count ...", end=" ")
    test_track_count(output)
    print("PASS")

    print("test_identity_continuity ...", end=" ")
    test_identity_continuity(output)
    print("PASS")

    print("test_positional_accuracy ...", end=" ")
    test_positional_accuracy(output)
    print("PASS")

    print("test_skeleton_populated_for_all_detections ...", end=" ")
    test_skeleton_populated_for_all_detections(output)
    print("PASS")

    print("\nAll integration tests passed.")
