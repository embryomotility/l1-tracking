#!/usr/bin/env python3
"""
@name: apply_tracklet_links.py
@description: Applies manual tracklet-link corrections to the *_linked.csv
working copies of the tracker output.

Reads ``processing/tracklet_links.json`` (written by viewer/link_tracklets.py)
and rewrites ``trajectories_linked.csv``, ``skeletons_linked.csv``, and
``metrics_linked.csv`` with merged track IDs.  Handles transitive chains
(A → B → C all become A).

The original tracker outputs (``trajectories.csv``, ``skeletons.csv``,
``metrics.csv``) are never modified.

Also appends ground-truth link pairs to
``$EMOTILITY_ROOT/training/l1/mlp_tracker/link_pairs.csv`` for MLP tracker
training.  Rows in that file record the last observed position of the source
tracklet and the first observed position of the target tracklet.

Usage
-----
    python scripts/apply_tracklet_links.py -d <data_dir> [--dry-run]

Options
-------
    -d / --data-dir   Root dataset directory.
    --dry-run         Print the ID remapping without modifying any files.

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.aux import (
    path_trajectories_linked,
    path_skeletons_linked,
    path_metrics_linked,
    path_tracklet_links,
    path_tracklet_swaps,
)

# MLP training CSV columns
_LINK_PAIR_FIELDS = [
    'dataset', 'from_track', 'from_frame', 'to_track', 'to_frame',
    'from_cx', 'from_cy', 'to_cx', 'to_cy',
]

# metrics.csv columns (reproduced to avoid circular import)
_MET_FIELDS = [
    'track_id', 'first_frame', 'last_frame', 'n_frames', 'n_frames_clean',
    'mean_speed', 'std_speed', 'total_distance', 'speed_unit',
]


# ---------------------------------------------------------------------------
# Union-Find for transitive link resolution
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
        """Merge the sets containing *a* and *b*, keeping *a* as root.

        Parameters
        ----------
        a : int
            Source track (the identity that survives).
        b : int
            Target track (will be renumbered to ``a``'s representative).
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # Always keep the root of *a* as the canonical ID.
        self._parent[rb] = ra


def _resolve_links(links: list[tuple[int, int]]) -> dict[int, int]:
    """Build a full track_id → canonical_id mapping from a link list.

    Parameters
    ----------
    links : list of (from_id, to_id)
        Directed links where to_id is a continuation of from_id.

    Returns
    -------
    dict[int, int]
        Maps each track_id that appears in any link to its canonical
        (surviving) ID.  Tracks not involved in any link are absent from the
        dict (they keep their own ID unchanged).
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
# Swap application
# ---------------------------------------------------------------------------

def _apply_swaps_to_rows(
    rows: list[dict],
    swaps: list[tuple[int, int, int]],
) -> None:
    """Apply track-swap corrections to trajectory/skeleton rows in-place.

    Swaps are applied in chronological order. For swap (frame_F, A, B): every
    row with frame_idx >= frame_F has track IDs A and B exchanged.  Multiple
    swaps compose: the output identity of one swap is the input for the next.

    Parameters
    ----------
    rows : list[dict]
        Trajectory or skeleton rows (modified in-place).
    swaps : list of (frame_idx, track_a, track_b)
        Swap events; need not be pre-sorted.
    """
    if not swaps:
        return
    swaps_sorted = sorted(swaps, key=lambda s: s[0])
    for row in rows:
        fidx = int(row['frame_idx'])
        tid = int(row['track_id'])
        for swap_frame, ta, tb in swaps_sorted:
            if fidx >= swap_frame:
                if tid == ta:
                    tid = tb
                elif tid == tb:
                    tid = ta
        row['track_id'] = str(tid)


# ---------------------------------------------------------------------------
# Core apply logic
# ---------------------------------------------------------------------------

def _apply_to_trajectories(
    in_path: Path,
    out_path: Path,
    id_map: dict[int, int],
    dry_run: bool,
    swaps: list[tuple[int, int, int]] | None = None,
) -> dict[int, list[dict]]:
    """Rewrite trajectories_linked.csv with updated track IDs.

    Parameters
    ----------
    in_path : Path
        Source trajectories_linked.csv.
    out_path : Path
        Destination (same file in practice; written atomically).
    id_map : dict[int, int]
        track_id remapping; absent keys are unchanged.
    dry_run : bool
        If True, parse and return rows without writing.
    swaps : list of (frame_idx, track_a, track_b) or None
        Track-swap events to apply before the id_map rename.

    Returns
    -------
    dict[int, list[dict]]
        Updated rows grouped by canonical track_id (for metrics recomputation).
    """
    with open(in_path, newline='') as fh:
        rows = list(csv.DictReader(fh))

    if swaps:
        _apply_swaps_to_rows(rows, swaps)

    for row in rows:
        old_id = int(row['track_id'])
        row['track_id'] = str(id_map.get(old_id, old_id))

    rows.sort(key=lambda r: (int(r['track_id']), int(r['frame_idx'])))

    if not dry_run:
        fieldnames = list(rows[0].keys()) if rows else []
        with open(out_path, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    by_track: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_track[int(row['track_id'])].append(row)
    return by_track


def _apply_to_skeletons(
    in_path: Path,
    out_path: Path,
    id_map: dict[int, int],
    dry_run: bool,
    swaps: list[tuple[int, int, int]] | None = None,
) -> None:
    """Rewrite skeletons_linked.csv with updated track IDs.

    Parameters
    ----------
    in_path : Path
        Source skeletons_linked.csv.
    out_path : Path
        Destination path.
    id_map : dict[int, int]
        track_id remapping.
    dry_run : bool
        If True, skip writing.
    swaps : list of (frame_idx, track_a, track_b) or None
        Track-swap events to apply before the id_map rename.
    """
    with open(in_path, newline='') as fh:
        rows = list(csv.DictReader(fh))

    if swaps:
        _apply_swaps_to_rows(rows, swaps)

    for row in rows:
        old_id = int(row['track_id'])
        row['track_id'] = str(id_map.get(old_id, old_id))

    rows.sort(key=lambda r: (int(r['track_id']), int(r['frame_idx']), int(r['point_idx'])))

    if not dry_run:
        fieldnames = list(rows[0].keys()) if rows else []
        with open(out_path, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _recompute_metrics(
    by_track: dict[int, list[dict]],
    out_path: Path,
    dry_run: bool,
) -> None:
    """Recompute metrics_linked.csv from updated trajectory rows.

    Parameters
    ----------
    by_track : dict[int, list[dict]]
        Trajectory rows grouped by (already-remapped) track_id.
    out_path : Path
        Destination metrics_linked.csv.
    dry_run : bool
        If True, skip writing.
    """
    import numpy as np

    if dry_run:
        return

    with open(out_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=_MET_FIELDS)
        writer.writeheader()

        for track_id in sorted(by_track):
            rows  = by_track[track_id]
            clean = [r for r in rows if r.get('occluded', '0').strip().lower()
                     not in ('1', 'true', 'yes')]

            first_frame = min(int(r['frame_idx']) for r in rows)
            last_frame  = max(int(r['frame_idx']) for r in rows)
            speeds      = [float(r['speed']) for r in clean] if clean else []
            mean_speed  = float(np.mean(speeds)) if speeds else 0.0
            std_speed   = float(np.std(speeds))  if speeds else 0.0
            speed_unit  = rows[0].get('speed_unit', 'px/s') if rows else 'px/s'
            # Infer dt from first two frames if possible; fall back to 1.
            dt = 1.0
            if len(rows) >= 2:
                f0 = float(rows[0].get('timestamp', 0))
                f1 = float(rows[1].get('timestamp', 0))
                if f1 > f0:
                    dt = f1 - f0
            total_dist = sum(speeds) * dt

            writer.writerow({
                'track_id':       track_id,
                'first_frame':    first_frame,
                'last_frame':     last_frame,
                'n_frames':       len(rows),
                'n_frames_clean': len(clean),
                'mean_speed':     round(mean_speed, 4),
                'std_speed':      round(std_speed, 4),
                'total_distance': round(total_dist, 4),
                'speed_unit':     speed_unit,
            })


def _append_mlp_training_pairs(
    dataset_dir: str,
    links: list[tuple[int, int]],
    id_map: dict[int, int],
    by_track: dict[int, list[dict]],
    dry_run: bool,
) -> None:
    """Append ground-truth link pairs to the MLP tracker training CSV.

    Each (A, B) link provides one positive training sample: the last observed
    detection of tracklet A paired with the first observed detection of tracklet
    B belong to the same worm.  After ID remapping, A and B may share a
    canonical ID; the original from/to IDs are recorded for provenance.

    Parameters
    ----------
    dataset_dir : str
        Root dataset directory (used as dataset identifier).
    links : list of (from_id, to_id)
        Raw link pairs before remapping.
    id_map : dict[int, int]
        track_id remapping (used to look up rows in by_track).
    by_track : dict[int, list[dict]]
        Trajectory rows indexed by canonical (post-remap) track_id.
    dry_run : bool
        If True, print pairs without writing.
    """
    root = os.getenv('EMOTILITY_ROOT')
    if root is None:
        print("  Warning: EMOTILITY_ROOT not set; skipping MLP training pair export")
        return

    out_dir = Path(root) / 'training' / 'l1' / 'mlp_tracker'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'link_pairs.csv'

    dataset_id = str(Path(dataset_dir).resolve().name)
    new_rows: list[dict] = []

    for from_id, to_id in links:
        canon_from = id_map.get(from_id, from_id)
        canon_to   = id_map.get(to_id, to_id)

        from_rows = by_track.get(canon_from, [])
        to_rows   = by_track.get(canon_to, [])

        if not from_rows or not to_rows:
            continue

        # Last frame of source before the link point.
        last_row  = max(from_rows, key=lambda r: int(r['frame_idx']))
        first_row = min(to_rows,   key=lambda r: int(r['frame_idx']))

        new_rows.append({
            'dataset':    dataset_id,
            'from_track': from_id,
            'from_frame': last_row['frame_idx'],
            'to_track':   to_id,
            'to_frame':   first_row['frame_idx'],
            'from_cx':    last_row['cx'],
            'from_cy':    last_row['cy'],
            'to_cx':      first_row['cx'],
            'to_cy':      first_row['cy'],
        })

    if dry_run:
        print(f"  [dry-run] Would append {len(new_rows)} MLP training pairs to {out_path}")
        for r in new_rows:
            print(f"    {r}")
        return

    file_exists = out_path.exists()
    with open(out_path, 'a', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=_LINK_PAIR_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(new_rows)

    print(f"  Appended {len(new_rows)} MLP training pairs to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and apply tracklet link corrections."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '-d', '--data-dir', dest='data_dir', required=True,
        help='Root data directory',
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Print the ID remapping without modifying any files',
    )
    args = parser.parse_args()
    data_dir = args.data_dir
    dry_run  = args.dry_run

    # Load swaps
    swaps_path = path_tracklet_swaps(data_dir)
    swaps: list[tuple[int, int, int]] = []
    if swaps_path.exists():
        with open(swaps_path) as fh:
            payload = json.load(fh)
        swaps = [(d['frame_idx'], d['track_a'], d['track_b'])
                 for d in payload.get('swaps', [])]
        print(f"Loaded {len(swaps)} swaps from {swaps_path}")
        for f, a, b in sorted(swaps):
            print(f"  frame {f}: {a} <-> {b}")

    # Load links
    links_path = path_tracklet_links(data_dir)
    links: list[tuple[int, int]] = []
    if links_path.exists():
        with open(links_path) as fh:
            payload = json.load(fh)
        links = [(d['from_id'], d['to_id']) for d in payload.get('links', [])]
        print(f"Loaded {len(links)} links from {links_path}")

    if not links and not swaps:
        print("No links or swaps to apply.")
        return

    # Resolve transitive link chains
    id_map = _resolve_links(links) if links else {}
    if id_map:
        print("Track ID remapping from links:")
        for old, new in sorted(id_map.items()):
            print(f"  {old} -> {new}")

    if dry_run:
        print("[dry-run] No files modified.")
        return

    # Apply to trajectories
    traj_path = path_trajectories_linked(data_dir)
    if not traj_path.exists():
        print(f"trajectories_linked.csv not found at {traj_path}; run the tracker first.")
        return
    by_track = _apply_to_trajectories(traj_path, traj_path, id_map, dry_run=False,
                                       swaps=swaps)
    print(f"Updated {traj_path}")

    # Apply to skeletons
    skel_path = path_skeletons_linked(data_dir)
    if skel_path.exists():
        _apply_to_skeletons(skel_path, skel_path, id_map, dry_run=False, swaps=swaps)
        print(f"Updated {skel_path}")
    else:
        print(f"Skipping skeletons (not found: {skel_path})")

    # Recompute metrics
    met_path = path_metrics_linked(data_dir)
    _recompute_metrics(by_track, met_path, dry_run=False)
    print(f"Updated {met_path}")

    # MLP training pairs (only for link events, not swaps)
    if links:
        _append_mlp_training_pairs(data_dir, links, id_map, by_track, dry_run=False)


if __name__ == '__main__':
    main()
