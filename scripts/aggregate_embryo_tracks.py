#!/usr/bin/env python3
"""
Aggregate embryo detections and larval tracks into a coherent worm index.

Links each embryo ROI (from ``processing/embryo/hatch_frames.json``) to the
primary larval track that originated from it, identifies spurious short tracks
produced during hatching, and flags tracks that exit or re-enter the field of
view.  Outputs two files:

``processing/worm_index.csv``
    One row per worm identity, with columns:
    worm_id, embryo_id, hatch_frame, embryo_cx, embryo_cy,
    primary_track_id, first_larval_frame, last_larval_frame,
    left_fov, fov_return, pre_existing, n_spurious_tracks

``processing/worm_tracks.csv``
    Per-frame trajectory keyed by worm_id (spurious tracks excluded):
    worm_id, frame_idx, timestamp, cx, cy, speed, occluded

Usage
-----
    python scripts/aggregate_embryo_tracks.py -d <data_dir> [options]

Options
-------
    --match-radius      Pixel radius for embryo→track matching (default 80).
    --hatch-window      Frames either side of hatch event to search for
                        candidate tracks (default 50).
    --min-track-frames  Tracks shorter than this are considered spurious
                        (default 10).
    --fov-boundary      Pixel distance from image edge for FOV detection
                        (default 50).
    --dry-run           Print assignments without writing output files.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_embryo_hatch_frames, path_bf_pointer
from tracking.aux import (
    path_trajectories_linked,
    path_metrics_linked,
    path_worm_index,
    path_worm_tracks,
)
from pipemanager.imgstruct import NDTiffGrid

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

_WORM_INDEX_FIELDS = [
    'worm_id', 'embryo_id', 'hatch_frame', 'embryo_cx', 'embryo_cy',
    'primary_track_id', 'first_larval_frame', 'last_larval_frame',
    'left_fov', 'fov_return', 'pre_existing', 'n_spurious_tracks',
]

_WORM_TRACKS_FIELDS = [
    'worm_id', 'frame_idx', 'timestamp', 'cx', 'cy', 'speed', 'occluded',
]


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass
class TrackInfo:
    """Endpoint summary for a single larval track."""
    track_id: int
    first_frame: int
    last_frame: int
    n_frames: int
    first_cx: float
    first_cy: float
    last_cx: float
    last_cy: float
    left_fov: bool = False
    fov_return: bool = False


@dataclass
class WormRecord:
    """Aggregated identity record written to worm_index.csv."""
    worm_id: int
    embryo_id: int              # roi_id from hatch_frames.json; -1 if unmatched
    hatch_frame: int            # -1 if no hatch detected or not applicable
    embryo_cx: float            # embryo centroid at frame 0; -1 if none
    embryo_cy: float
    primary_track_id: int       # main larval track_id; -1 if no track
    first_larval_frame: int
    last_larval_frame: int
    left_fov: bool
    fov_return: bool
    pre_existing: bool          # True when first_larval_frame == 0
    n_spurious_tracks: int


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _load_hatch_frames(data_dir: str) -> list[dict]:
    """Load embryo hatch-frame records from hatch_frames.json.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list[dict]
        Each entry has keys: roi_id, cx, cy, created_at_frame,
        hatching_at_frame.  Returns an empty list if the file is absent.
    """
    p = path_embryo_hatch_frames(data_dir)
    if not p.exists():
        return []
    with open(p) as fh:
        data = json.load(fh)
    # Normalize missing or null hatch frames to -1 so callers can use int comparisons.
    for entry in data:
        if entry.get('hatching_at_frame') is None:
            entry['hatching_at_frame'] = -1
    return data


def _load_track_info(data_dir: str) -> dict[int, TrackInfo]:
    """Build a TrackInfo record for every track in trajectories_linked.csv.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    dict[int, TrackInfo]
        Maps track_id → TrackInfo with first/last frame and centroid.
    """
    traj_path = path_trajectories_linked(data_dir)
    if not traj_path.exists():
        return {}

    # Collect per-track rows sorted by frame.
    by_track: dict[int, list[dict]] = defaultdict(list)
    with open(traj_path, newline='') as fh:
        for row in csv.DictReader(fh):
            by_track[int(row['track_id'])].append(row)

    metrics_path = path_metrics_linked(data_dir)
    metrics: dict[int, dict] = {}
    if metrics_path.exists():
        with open(metrics_path, newline='') as fh:
            for row in csv.DictReader(fh):
                metrics[int(row['track_id'])] = row

    result: dict[int, TrackInfo] = {}
    for tid, rows in by_track.items():
        rows.sort(key=lambda r: int(r['frame_idx']))
        first_row = rows[0]
        last_row  = rows[-1]
        n_frames  = int(metrics[tid]['n_frames']) if tid in metrics else len(rows)
        result[tid] = TrackInfo(
            track_id    = tid,
            first_frame = int(first_row['frame_idx']),
            last_frame  = int(last_row['frame_idx']),
            n_frames    = n_frames,
            first_cx    = float(first_row['cx']),
            first_cy    = float(first_row['cy']),
            last_cx     = float(last_row['cx']),
            last_cy     = float(last_row['cy']),
        )
    return result


# ---------------------------------------------------------------------------
# FOV classification
# ---------------------------------------------------------------------------

def _classify_fov(
    tracks: dict[int, TrackInfo],
    img_h: int,
    img_w: int,
    fov_boundary: int,
) -> None:
    """Mark TrackInfo.left_fov and .fov_return in-place.

    A track *left_fov* if its last position is within *fov_boundary* pixels
    of any image edge.  A track *fov_return* if it is not the result of frame-0
    initialisation and its first position is within *fov_boundary* pixels of
    any image edge.

    Parameters
    ----------
    tracks : dict[int, TrackInfo]
        Track records (modified in-place).
    img_h, img_w : int
        Image dimensions in pixels.
    fov_boundary : int
        Pixel distance from edge considered "near boundary".
    """
    def _near_edge(cx: float, cy: float) -> bool:
        return (
            cx < fov_boundary or cx > img_w - fov_boundary or
            cy < fov_boundary or cy > img_h - fov_boundary
        )

    for t in tracks.values():
        t.left_fov   = _near_edge(t.last_cx,  t.last_cy)
        t.fov_return = t.first_frame > 0 and _near_edge(t.first_cx, t.first_cy)


# ---------------------------------------------------------------------------
# Embryo → track matching
# ---------------------------------------------------------------------------

def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    """Euclidean distance between two points."""
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _match_embryos_to_tracks(
    embryos: list[dict],
    tracks: dict[int, TrackInfo],
    match_radius: float,
    hatch_window: int,
    min_track_frames: int,
) -> tuple[dict[int, int], set[int]]:
    """Match each embryo to its primary larval track.

    For each embryo with a valid hatch frame, candidate tracks are those whose
    first appearance falls within *hatch_window* frames of the hatch event.
    Candidates shorter than *min_track_frames* within *match_radius* of the
    embryo are labelled spurious.  The nearest non-spurious candidate within
    *match_radius* is assigned as the primary track.

    Matching is greedy: embryos are processed in hatch-frame order and each
    track is assigned at most once.

    Parameters
    ----------
    embryos : list[dict]
        Records from hatch_frames.json.
    tracks : dict[int, TrackInfo]
        All track endpoint summaries.
    match_radius : float
        Maximum embryo-to-track-start distance for a valid match (px).
    hatch_window : int
        Frames either side of hatching_at_frame to search for candidates.
    min_track_frames : int
        Tracks below this length are considered spurious if near the embryo.

    Returns
    -------
    embryo_to_track : dict[int, int]
        Maps embryo roi_id → primary track_id.
    spurious_ids : set[int]
        Track IDs classified as spurious hatching artefacts.
    """
    # Sort embryos by hatch frame (unhatched embryos last).
    def _sort_key(e: dict) -> int:
        h = e.get('hatching_at_frame')
        return h if (h is not None and h >= 0) else 10_000_000

    embryos_sorted = sorted(embryos, key=_sort_key)

    available = set(tracks.keys())
    embryo_to_track: dict[int, int] = {}
    spurious_ids:    set[int]       = set()

    for emb in embryos_sorted:
        hatch_f = emb.get('hatching_at_frame', -1)
        if hatch_f < 0:
            continue  # embryo did not hatch — nothing to match

        ecx, ecy = float(emb['cx']), float(emb['cy'])
        lo, hi   = hatch_f - hatch_window, hatch_f + hatch_window

        candidates = [
            t for tid, t in tracks.items()
            if tid in available and lo <= t.first_frame <= hi
        ]

        # Classify spurious candidates for this embryo.
        for t in candidates:
            d = _dist(ecx, ecy, t.first_cx, t.first_cy)
            if d <= match_radius and t.n_frames < min_track_frames:
                spurious_ids.add(t.track_id)

        # Non-spurious candidates sorted by distance.
        non_spurious = [
            t for t in candidates
            if t.track_id not in spurious_ids
        ]
        non_spurious.sort(key=lambda t: _dist(ecx, ecy, t.first_cx, t.first_cy))

        for t in non_spurious:
            if _dist(ecx, ecy, t.first_cx, t.first_cy) <= match_radius:
                embryo_to_track[emb['roi_id']] = t.track_id
                available.discard(t.track_id)
                break

    return embryo_to_track, spurious_ids


# ---------------------------------------------------------------------------
# Worm record assembly
# ---------------------------------------------------------------------------

def _build_worm_records(
    embryos: list[dict],
    tracks: dict[int, TrackInfo],
    embryo_to_track: dict[int, int],
    spurious_ids: set[int],
) -> tuple[list[WormRecord], dict[int, int]]:
    """Assemble WormRecord list and the track_id → worm_id mapping.

    Assignment order:
    1. Matched embryos (sorted by hatch_frame).
    2. Pre-existing tracks (first_frame == 0) not matched to any embryo.
    3. Remaining unmatched non-spurious tracks (sorted by first_frame).

    Parameters
    ----------
    embryos : list[dict]
        Records from hatch_frames.json.
    tracks : dict[int, TrackInfo]
        All track endpoint summaries.
    embryo_to_track : dict[int, int]
        Embryo roi_id → primary track_id.
    spurious_ids : set[int]
        Track IDs to exclude from worm_id assignment.

    Returns
    -------
    worm_records : list[WormRecord]
    track_to_worm : dict[int, int]
        Maps track_id → worm_id for writing worm_tracks.csv.
    """
    embryo_by_roi = {e['roi_id']: e for e in embryos}
    track_to_worm: dict[int, int] = {}
    worm_records:  list[WormRecord] = []
    assigned_tracks: set[int] = set()
    worm_id = 1

    # Count spurious tracks per embryo.
    spurious_per_embryo: dict[int, int] = defaultdict(int)
    # A spurious track belongs to an embryo if it was found near that embryo.
    # We rebuild this from the matching logic: for each spurious track, find
    # the nearest embryo within hatch context.
    for emb in embryos:
        hatch_f = emb.get('hatching_at_frame', -1)
        if hatch_f < 0:
            continue
        ecx, ecy = float(emb['cx']), float(emb['cy'])
        for tid in spurious_ids:
            t = tracks.get(tid)
            if t is None:
                continue
            lo, hi = hatch_f - 50, hatch_f + 50  # use default window here
            if lo <= t.first_frame <= hi:
                d = _dist(ecx, ecy, t.first_cx, t.first_cy)
                if d <= 80:  # match_radius default — already filtered upstream
                    spurious_per_embryo[emb['roi_id']] += 1

    # 1. Matched embryos.
    def _hatch_sort(e: dict) -> int:
        h = e.get('hatching_at_frame')
        return h if (h is not None and h >= 0) else 10_000_000

    for emb in sorted(embryos, key=_hatch_sort):
        roi_id  = emb['roi_id']
        hatch_f = emb.get('hatching_at_frame', -1)
        ecx     = float(emb.get('cx', -1))
        ecy     = float(emb.get('cy', -1))

        if roi_id not in embryo_to_track:
            # Embryo with no matched track (e.g. hatch_f == -1 or nothing nearby).
            worm_records.append(WormRecord(
                worm_id           = worm_id,
                embryo_id         = roi_id,
                hatch_frame       = hatch_f,
                embryo_cx         = ecx,
                embryo_cy         = ecy,
                primary_track_id  = -1,
                first_larval_frame = -1,
                last_larval_frame  = -1,
                left_fov          = False,
                fov_return        = False,
                pre_existing      = False,
                n_spurious_tracks = spurious_per_embryo.get(roi_id, 0),
            ))
            worm_id += 1
            continue

        tid = embryo_to_track[roi_id]
        t   = tracks[tid]
        assigned_tracks.add(tid)
        track_to_worm[tid] = worm_id
        worm_records.append(WormRecord(
            worm_id           = worm_id,
            embryo_id         = roi_id,
            hatch_frame       = hatch_f,
            embryo_cx         = ecx,
            embryo_cy         = ecy,
            primary_track_id  = tid,
            first_larval_frame = t.first_frame,
            last_larval_frame  = t.last_frame,
            left_fov          = t.left_fov,
            fov_return        = t.fov_return,
            pre_existing      = t.first_frame == 0,
            n_spurious_tracks = spurious_per_embryo.get(roi_id, 0),
        ))
        worm_id += 1

    # 2. Pre-existing (frame-0) unmatched tracks.
    pre_existing = sorted(
        [t for tid, t in tracks.items()
         if tid not in assigned_tracks
         and tid not in spurious_ids
         and t.first_frame == 0],
        key=lambda t: t.track_id,
    )
    for t in pre_existing:
        assigned_tracks.add(t.track_id)
        track_to_worm[t.track_id] = worm_id
        worm_records.append(WormRecord(
            worm_id           = worm_id,
            embryo_id         = -1,
            hatch_frame       = -1,
            embryo_cx         = -1.0,
            embryo_cy         = -1.0,
            primary_track_id  = t.track_id,
            first_larval_frame = t.first_frame,
            last_larval_frame  = t.last_frame,
            left_fov          = t.left_fov,
            fov_return        = t.fov_return,
            pre_existing      = True,
            n_spurious_tracks = 0,
        ))
        worm_id += 1

    # 3. Remaining unmatched non-spurious tracks.
    remaining = sorted(
        [t for tid, t in tracks.items()
         if tid not in assigned_tracks and tid not in spurious_ids],
        key=lambda t: (t.first_frame, t.track_id),
    )
    for t in remaining:
        track_to_worm[t.track_id] = worm_id
        worm_records.append(WormRecord(
            worm_id           = worm_id,
            embryo_id         = -1,
            hatch_frame       = -1,
            embryo_cx         = -1.0,
            embryo_cy         = -1.0,
            primary_track_id  = t.track_id,
            first_larval_frame = t.first_frame,
            last_larval_frame  = t.last_frame,
            left_fov          = t.left_fov,
            fov_return        = t.fov_return,
            pre_existing      = False,
            n_spurious_tracks = 0,
        ))
        worm_id += 1

    return worm_records, track_to_worm


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _write_worm_index(
    data_dir: str,
    records: list[WormRecord],
    dry_run: bool,
) -> None:
    """Write worm_index.csv from WormRecord list.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    records : list[WormRecord]
        Assembled worm identities.
    dry_run : bool
        If True, print a summary without writing.
    """
    if dry_run:
        print(f"  [dry-run] Would write {len(records)} rows to worm_index.csv")
        for r in records:
            print(f"    worm {r.worm_id}: embryo={r.embryo_id} "
                  f"hatch={r.hatch_frame} track={r.primary_track_id} "
                  f"pre={r.pre_existing} left_fov={r.left_fov} "
                  f"return={r.fov_return} spurious={r.n_spurious_tracks}")
        return

    p = path_worm_index(data_dir)
    with open(p, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=_WORM_INDEX_FIELDS)
        writer.writeheader()
        for r in records:
            writer.writerow({
                'worm_id':           r.worm_id,
                'embryo_id':         r.embryo_id,
                'hatch_frame':       r.hatch_frame,
                'embryo_cx':         round(r.embryo_cx, 2),
                'embryo_cy':         round(r.embryo_cy, 2),
                'primary_track_id':  r.primary_track_id,
                'first_larval_frame': r.first_larval_frame,
                'last_larval_frame':  r.last_larval_frame,
                'left_fov':          int(r.left_fov),
                'fov_return':        int(r.fov_return),
                'pre_existing':      int(r.pre_existing),
                'n_spurious_tracks': r.n_spurious_tracks,
            })


def _write_worm_tracks(
    data_dir: str,
    track_to_worm: dict[int, int],
    dry_run: bool,
) -> None:
    """Write worm_tracks.csv by remapping track_id → worm_id.

    Spurious tracks (absent from *track_to_worm*) are excluded.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    track_to_worm : dict[int, int]
        Maps track_id → worm_id for included tracks.
    dry_run : bool
        If True, count rows without writing.
    """
    traj_path = path_trajectories_linked(data_dir)
    if not traj_path.exists():
        print(f"  trajectories_linked.csv not found; skipping worm_tracks.csv")
        return

    included_rows: list[dict] = []
    with open(traj_path, newline='') as fh:
        for row in csv.DictReader(fh):
            tid = int(row['track_id'])
            if tid not in track_to_worm:
                continue
            included_rows.append({
                'worm_id':   track_to_worm[tid],
                'frame_idx': row['frame_idx'],
                'timestamp': row['timestamp'],
                'cx':        row['cx'],
                'cy':        row['cy'],
                'speed':     row['speed'],
                'occluded':  row['occluded'],
            })

    included_rows.sort(key=lambda r: (r['worm_id'], int(r['frame_idx'])))

    if dry_run:
        print(f"  [dry-run] Would write {len(included_rows)} rows to worm_tracks.csv")
        return

    p = path_worm_tracks(data_dir)
    with open(p, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=_WORM_TRACKS_FIELDS)
        writer.writeheader()
        writer.writerows(included_rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the embryo-track aggregation."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '-d', '--data-dir', dest='data_dir', required=True,
        help='Root data directory',
    )
    parser.add_argument(
        '--match-radius', type=float, default=80.0,
        help='Pixel radius for embryo→track matching (default: 80)',
    )
    parser.add_argument(
        '--hatch-window', type=int, default=50,
        help='Frames either side of hatch event to search for candidates (default: 50)',
    )
    parser.add_argument(
        '--min-track-frames', type=int, default=10,
        help='Tracks shorter than this are considered spurious (default: 10)',
    )
    parser.add_argument(
        '--fov-boundary', type=int, default=50,
        help='Pixel distance from image edge for FOV detection (default: 50)',
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Print assignments without writing output files',
    )
    args = parser.parse_args()
    data_dir = args.data_dir

    # Image dimensions for FOV classification.
    print(f"Opening NDTiffGrid from {data_dir} ...")
    try:
        grid = NDTiffGrid(path_bf_pointer(data_dir))
        img_h, img_w = grid.array_shape()
        print(f"  Image shape: {img_h}x{img_w}")
    except Exception as exc:
        print(f"  Warning: could not open image grid ({exc}); skipping FOV detection",
              file=sys.stderr)
        img_h = img_w = 0

    # Load embryo hatch records.
    embryos = _load_hatch_frames(data_dir)
    if embryos:
        print(f"Loaded {len(embryos)} embryo records from hatch_frames.json")
    else:
        print("No hatch_frames.json found — proceeding with tracks only")

    # Load track endpoint summaries.
    print("Loading track info from trajectories_linked.csv ...")
    tracks = _load_track_info(data_dir)
    if not tracks:
        print("No tracks found; nothing to aggregate.", file=sys.stderr)
        sys.exit(1)
    print(f"  {len(tracks)} tracks loaded")

    # FOV classification.
    if img_h > 0 and img_w > 0:
        _classify_fov(tracks, img_h, img_w, args.fov_boundary)
        n_left    = sum(1 for t in tracks.values() if t.left_fov)
        n_return  = sum(1 for t in tracks.values() if t.fov_return)
        print(f"  FOV exits: {n_left}   FOV returns: {n_return}")

    # Embryo → track matching.
    embryo_to_track: dict[int, int] = {}
    spurious_ids:    set[int]       = set()
    if embryos:
        print("Matching embryos to tracks ...")
        embryo_to_track, spurious_ids = _match_embryos_to_tracks(
            embryos, tracks,
            match_radius    = args.match_radius,
            hatch_window    = args.hatch_window,
            min_track_frames = args.min_track_frames,
        )
        print(f"  {len(embryo_to_track)} embryo→track matches")
        print(f"  {len(spurious_ids)} spurious tracks identified")
        for roi_id, tid in sorted(embryo_to_track.items()):
            print(f"    embryo {roi_id} → track {tid}")

    # Build worm records and track→worm mapping.
    worm_records, track_to_worm = _build_worm_records(
        embryos, tracks, embryo_to_track, spurious_ids,
    )
    print(f"Assigned {len(worm_records)} worm IDs "
          f"({len(track_to_worm)} tracks included, "
          f"{len(spurious_ids)} spurious excluded)")

    if args.dry_run:
        _write_worm_index(data_dir, worm_records, dry_run=True)
        _write_worm_tracks(data_dir, track_to_worm, dry_run=True)
        print("[dry-run] No files written.")
        return

    _write_worm_index(data_dir, worm_records, dry_run=False)
    print(f"Wrote {path_worm_index(data_dir)}")

    _write_worm_tracks(data_dir, track_to_worm, dry_run=False)
    print(f"Wrote {path_worm_tracks(data_dir)}")


if __name__ == '__main__':
    main()
