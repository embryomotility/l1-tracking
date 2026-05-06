#!/usr/bin/env python3
"""
Cold-start initialization of worm_tracks.npy from worm_index.csv.

For each worm with a known primary_track_id, propagates that track's full
extent into the dense (W, T, 3) array.  For worms without a primary track
but with embryo position data, uses spatial proximity to find the nearest
larva detection at the hatch frame.

Output
------
processing/worm_tracks.npy   — shape (W, T, 3), float32
                               axis-2 = [track_id, cx, cy], -1 if unassigned
processing/worm_tracks_assigned.csv  — human-readable rows, track_id >= 0 only

Usage
-----
    python scripts/init_worm_tracks.py -d <data_dir> [--window 50]
        [--match-radius 80] [--overwrite]
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.aux import (
    path_trajectories_linked,
    path_worm_index,
    path_worm_tracks_npy,
    path_worm_tracks_assigned_csv,
)


# ---------------------------------------------------------------------------
# Trajectory loader
# ---------------------------------------------------------------------------

def _load_trajectories(
    data_dir: str,
) -> tuple[dict[int, list[tuple[int, float, float]]], dict[int, list[tuple[int, float, float]]]]:
    """Load trajectories_linked.csv into per-frame and per-track lookups.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple of (by_frame, by_track)
        by_frame: frame_idx → list of (track_id, cx, cy)
        by_track: track_id → sorted list of (frame_idx, cx, cy)
    """
    traj_path = path_trajectories_linked(data_dir)
    by_frame: dict[int, list] = defaultdict(list)
    by_track: dict[int, list] = defaultdict(list)

    if not traj_path.exists():
        return by_frame, by_track

    with open(traj_path, newline='') as fh:
        for row in csv.DictReader(fh):
            fidx = int(row['frame_idx'])
            tid  = int(row['track_id'])
            cx   = float(row['cx'])
            cy   = float(row['cy'])
            by_frame[fidx].append((tid, cx, cy))
            by_track[tid].append((fidx, cx, cy))

    for tid in by_track:
        by_track[tid].sort(key=lambda t: t[0])

    return by_frame, by_track


# ---------------------------------------------------------------------------
# Propagation helper
# ---------------------------------------------------------------------------

def _propagate_track(
    worm_tracks: np.ndarray,
    w_idx: int,
    track_id: int,
    start_frame: int,
    by_frame: dict,
) -> int:
    """Fill worm_tracks[w_idx] with *track_id* in all consecutive frames.

    Walks forward and backward from *start_frame*, stopping at the first frame
    where *track_id* is absent or already assigned.

    Parameters
    ----------
    worm_tracks : np.ndarray
        Dense (W, T, 3) array, modified in-place.
    w_idx : int
        0-based worm index.
    track_id : int
        Track to propagate.
    start_frame : int
        Anchor frame (should contain track_id).
    by_frame : dict
        frame_idx → list of (track_id, cx, cy).

    Returns
    -------
    int
        Number of frames filled.
    """
    T = worm_tracks.shape[1]
    filled = 0

    def _get_cx_cy(f: int) -> tuple[float, float] | None:
        for tid, cx, cy in by_frame.get(f, []):
            if tid == track_id:
                return cx, cy
        return None

    # Fill at start_frame itself
    pos = _get_cx_cy(start_frame)
    if pos is not None and worm_tracks[w_idx, start_frame, 0] < 0:
        worm_tracks[w_idx, start_frame] = [track_id, pos[0], pos[1]]
        filled += 1

    # Forward
    for f in range(start_frame + 1, T):
        pos = _get_cx_cy(f)
        if pos is None:
            break
        if worm_tracks[w_idx, f, 0] >= 0:
            break
        worm_tracks[w_idx, f] = [track_id, pos[0], pos[1]]
        filled += 1

    # Backward
    for f in range(start_frame - 1, -1, -1):
        pos = _get_cx_cy(f)
        if pos is None:
            break
        if worm_tracks[w_idx, f, 0] >= 0:
            break
        worm_tracks[w_idx, f] = [track_id, pos[0], pos[1]]
        filled += 1

    return filled


# ---------------------------------------------------------------------------
# Proximity search
# ---------------------------------------------------------------------------

def _find_nearest_track(
    embryo_cx: float,
    embryo_cy: float,
    hatch_frame: int,
    by_frame: dict,
    by_track: dict,
    window: int,
    match_radius: float,
    assigned_tracks: set[int],
) -> int:
    """Find the closest unassigned track starting near the embryo position.

    Parameters
    ----------
    embryo_cx, embryo_cy : float
        Embryo centroid.
    hatch_frame : int
        Approximate frame when the larva first appears.
    by_frame : dict
        frame_idx → list of (track_id, cx, cy).
    by_track : dict
        track_id → sorted list of (frame_idx, cx, cy).
    window : int
        Search window half-width in frames around hatch_frame.
    match_radius : float
        Maximum distance in pixels to count as a match.
    assigned_tracks : set[int]
        Track IDs already assigned to other worms (excluded from search).

    Returns
    -------
    int
        Best matching track_id, or -1 if none found.
    """
    best_tid = -1
    best_dist = float('inf')

    for f in range(max(0, hatch_frame - window), hatch_frame + window + 1):
        for tid, cx, cy in by_frame.get(f, []):
            if tid in assigned_tracks:
                continue
            # Use the track's first position for distance calculation
            first_cx, first_cy = by_track[tid][0][1], by_track[tid][0][2]
            dist = ((first_cx - embryo_cx) ** 2 + (first_cy - embryo_cy) ** 2) ** 0.5
            if dist < best_dist and dist <= match_radius:
                best_dist = dist
                best_tid = tid

    return best_tid


# ---------------------------------------------------------------------------
# CSV companion writer
# ---------------------------------------------------------------------------

def _write_companion_csv(
    worm_tracks: np.ndarray,
    worms: list[dict],
    data_dir: str,
) -> None:
    """Write worm_tracks_assigned.csv from the dense array.

    Parameters
    ----------
    worm_tracks : np.ndarray
        Dense (W, T, 3) float32 array.
    worms : list[dict]
        Worm records sorted by worm_id.
    data_dir : str
        Root data directory.
    """
    out_path = path_worm_tracks_assigned_csv(data_dir)
    W, T, _ = worm_tracks.shape
    with open(out_path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['worm_id', 'frame_idx', 'track_id', 'cx', 'cy'])
        for w_idx, worm in enumerate(worms):
            wid = worm['worm_id']
            for f in range(T):
                tid = worm_tracks[w_idx, f, 0]
                if tid >= 0:
                    cx = worm_tracks[w_idx, f, 1]
                    cy = worm_tracks[w_idx, f, 2]
                    writer.writerow([wid, f, int(tid), round(cx, 2), round(cy, 2)])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and initialize worm_tracks.npy."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-d', '--data-dir', dest='data_dir', required=True,
                        help='Root data directory')
    parser.add_argument('--window', type=int, default=50,
                        help='Hatch-frame search window half-width (default: 50)')
    parser.add_argument('--match-radius', type=float, default=80.0,
                        dest='match_radius',
                        help='Maximum embryo-to-track distance in pixels (default: 80)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing worm_tracks.npy if present')
    args = parser.parse_args()
    data_dir = args.data_dir

    out_npy = path_worm_tracks_npy(data_dir)
    if out_npy.exists() and not args.overwrite:
        print(f"worm_tracks.npy already exists at {out_npy}. Use --overwrite to replace.")
        sys.exit(0)

    # Load worm index
    wi_path = path_worm_index(data_dir)
    if not wi_path.exists():
        print(f"worm_index.csv not found at {wi_path}", file=sys.stderr)
        sys.exit(1)

    worms: list[dict] = []
    with open(wi_path, newline='') as fh:
        for row in csv.DictReader(fh):
            worms.append({
                'worm_id':          int(row['worm_id']),
                'primary_track_id': int(row['primary_track_id']),
                'hatch_frame':      int(row['hatch_frame']),
                'embryo_cx':        float(row['embryo_cx']),
                'embryo_cy':        float(row['embryo_cy']),
                'first_larval_frame': int(row['first_larval_frame']),
            })
    worms.sort(key=lambda w: w['worm_id'])
    W = len(worms)
    print(f"Loaded {W} worms from {wi_path}")

    # Load trajectories
    print("Loading trajectories_linked.csv ...")
    by_frame, by_track = _load_trajectories(data_dir)
    if not by_track:
        print("No trajectories found; run the tracker first.", file=sys.stderr)
        sys.exit(1)
    T = max(by_frame.keys()) + 1
    print(f"  {len(by_track)} tracks, {len(by_frame)} frames, T={T}")

    # Initialize array
    worm_tracks = np.full((W, T, 3), -1.0, dtype=np.float32)
    assigned_tracks: set[int] = set()

    # Assign each worm
    for w_idx, worm in enumerate(worms):
        wid = worm['worm_id']
        primary = worm['primary_track_id']

        if primary >= 0:
            start = max(0, worm['first_larval_frame'])
            if start not in by_frame:
                # Fall back to finding any frame where this track exists
                if primary in by_track:
                    start = by_track[primary][0][0]
                else:
                    print(f"  W{wid}: primary_track_id={primary} not in trajectories, skipping")
                    continue
            n = _propagate_track(worm_tracks, w_idx, primary, start, by_frame)
            assigned_tracks.add(primary)
            print(f"  W{wid}: track {primary} → {n} frames")

        elif worm['embryo_cx'] >= 0 and worm['hatch_frame'] >= 0:
            best = _find_nearest_track(
                worm['embryo_cx'], worm['embryo_cy'],
                worm['hatch_frame'], by_frame, by_track,
                args.window, args.match_radius, assigned_tracks,
            )
            if best >= 0:
                start = by_track[best][0][0]
                n = _propagate_track(worm_tracks, w_idx, best, start, by_frame)
                assigned_tracks.add(best)
                print(f"  W{wid}: proximity match track {best} → {n} frames")
            else:
                print(f"  W{wid}: no track found within {args.match_radius}px of embryo")
        else:
            print(f"  W{wid}: no primary track or embryo position; leaving unassigned")

    # Save
    np.save(out_npy, worm_tracks)
    print(f"Saved worm_tracks.npy → shape {worm_tracks.shape} ({out_npy})")

    csv_path = path_worm_tracks_assigned_csv(data_dir)
    _write_companion_csv(worm_tracks, worms, data_dir)
    assigned_count = int((worm_tracks[:, :, 0] >= 0).sum())
    print(f"Saved companion CSV → {assigned_count} assigned frames ({csv_path})")


if __name__ == '__main__':
    main()
