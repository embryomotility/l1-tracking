#!/usr/bin/env python3
"""
Convert legacy tracklet_links.json + tracklet_swaps.json into worm_tracks.npy.

Reads the old per-worm primary_track_id from worm_index.csv, resolves link
chains and swap corrections, then fills a dense (W, T, 3) array indexed by
(worm_index, frame_idx) with [track_id, cx, cy].

Use --dry-run to print per-worm coverage statistics without writing any files.

Usage
-----
    python scripts/migrate_worm_tracks.py -d <data_dir> [--dry-run]
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.aux import (
    path_trajectories_linked,
    path_tracklet_links,
    path_tracklet_swaps,
    path_worm_index,
    path_worm_tracks_npy,
    path_worm_tracks_assigned_csv,
)
from tracking.chain import build_merged_trajectory


# ---------------------------------------------------------------------------
# Union-find (mirrors apply_tracklet_links.py)
# ---------------------------------------------------------------------------

class _UnionFind:
    """Weighted union-find with path compression."""

    def __init__(self) -> None:
        self._parent: dict[int, int] = {}

    def _ensure(self, x: int) -> None:
        if x not in self._parent:
            self._parent[x] = x

    def find(self, x: int) -> int:
        """Return the canonical representative for *x*.

        Parameters
        ----------
        x : int
            Element to look up.

        Returns
        -------
        int
            Root representative.
        """
        self._ensure(x)
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        """Merge sets, keeping *a* as root.

        Parameters
        ----------
        a : int
            Source track (identity survives).
        b : int
            Target track (remapped to a's representative).
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        self._parent[rb] = ra


def _resolve_links(links: list[tuple[int, int]]) -> dict[int, int]:
    """Build a track_id → canonical_id mapping from a link list.

    Parameters
    ----------
    links : list of (from_id, to_id)
        Directed links.

    Returns
    -------
    dict[int, int]
        Maps each track_id to its canonical (surviving) ID.
    """
    uf = _UnionFind()
    for a, b in links:
        uf.union(a, b)
    mapping: dict[int, int] = {}
    for a, b in links:
        for x in (a, b):
            root = uf.find(x)
            if root != x:
                mapping[x] = root
    return mapping


# ---------------------------------------------------------------------------
# Trajectory loader
# ---------------------------------------------------------------------------

def _load_trajectories(
    data_dir: str,
) -> tuple[dict, dict]:
    """Load trajectories_linked.csv into per-track lookup.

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
    """Parse arguments and migrate legacy corrections to worm_tracks.npy."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-d', '--data-dir', dest='data_dir', required=True,
                        help='Root data directory')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print coverage stats without writing files')
    args = parser.parse_args()
    data_dir = args.data_dir
    dry_run  = args.dry_run

    # Load links
    links: list[tuple[int, int]] = []
    links_path = path_tracklet_links(data_dir)
    if links_path.exists():
        with open(links_path) as fh:
            payload = json.load(fh)
        links = [(d['from_id'], d['to_id']) for d in payload.get('links', [])]
        print(f"Loaded {len(links)} links from {links_path}")

    # Load swaps
    swaps: list[tuple[int, int, int]] = []
    swaps_path = path_tracklet_swaps(data_dir)
    if swaps_path.exists():
        with open(swaps_path) as fh:
            payload = json.load(fh)
        swaps = [(d['frame_idx'], d['track_a'], d['track_b'])
                 for d in payload.get('swaps', [])]
        print(f"Loaded {len(swaps)} swaps from {swaps_path}")

    # Resolve link chains
    link_map = _resolve_links(links) if links else {}
    if link_map:
        print("Link ID remapping:")
        for old, new in sorted(link_map.items()):
            print(f"  {old} → {new}")

    # Load worm index
    wi_path = path_worm_index(data_dir)
    if not wi_path.exists():
        print(f"worm_index.csv not found at {wi_path}", file=sys.stderr)
        sys.exit(1)

    worms: list[dict] = []
    with open(wi_path, newline='') as fh:
        for row in csv.DictReader(fh):
            worms.append({
                'worm_id':            int(row['worm_id']),
                'primary_track_id':   int(row['primary_track_id']),
                'first_larval_frame': int(row['first_larval_frame']),
                'last_larval_frame':  int(row['last_larval_frame']),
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
    print(f"  {len(by_track)} tracks, T={T}")

    # Build array
    worm_tracks = np.full((W, T, 3), -1.0, dtype=np.float32)

    for w_idx, worm in enumerate(worms):
        wid = worm['worm_id']
        primary = worm['primary_track_id']

        if primary < 0:
            print(f"  W{wid}: no primary_track_id → unassigned")
            continue

        canonical = link_map.get(primary, primary)
        rows = build_merged_trajectory(canonical, by_track, links, swaps)

        if not rows:
            print(f"  W{wid}: no trajectory data for track {canonical} → unassigned")
            continue

        # Clip to [first_larval_frame, last_larval_frame] when available
        fla = worm['first_larval_frame']
        lla = worm['last_larval_frame']
        if fla >= 0 and lla >= 0:
            rows = [(fi, tid, cx, cy) for fi, tid, cx, cy in rows if fla <= fi <= lla]

        for fi, tid, cx, cy in rows:
            if 0 <= fi < T:
                worm_tracks[w_idx, fi] = [tid, cx, cy]

        n_frames = sum(1 for fi, _, _, _ in rows if 0 <= fi < T)
        if not rows:
            print(f"  W{wid}: chain found but no frames in [{fla}, {lla}] → unassigned")
            continue
        f_min = min(r[0] for r in rows)
        f_max = max(r[0] for r in rows)
        tids  = sorted({r[1] for r in rows})
        print(f"  W{wid}: {n_frames} frames, tracks {tids}, span [{f_min}, {f_max}]")

    total_assigned = int((worm_tracks[:, :, 0] >= 0).sum())
    print(f"\nTotal assigned: {total_assigned} worm-frame slots "
          f"({total_assigned / (W * T) * 100:.1f}% of {W}×{T})")

    if dry_run:
        print("[dry-run] No files written.")
        return

    out_npy = path_worm_tracks_npy(data_dir)
    np.save(out_npy, worm_tracks)
    print(f"Saved → {out_npy}  shape {worm_tracks.shape}")

    _write_companion_csv(worm_tracks, worms, data_dir)
    print(f"Saved → {path_worm_tracks_assigned_csv(data_dir)}")


if __name__ == '__main__':
    main()
