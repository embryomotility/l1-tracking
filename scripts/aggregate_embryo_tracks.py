#!/usr/bin/env python3
"""
Aggregate embryo detections and larval tracks into a coherent worm index.

Links each embryo ROI (from ``processing/embryo/hatch_frames.json``) to the
primary larval track that originated from it, identifies spurious tracks
produced during hatching (those whose entire trajectory lies within a single
embryo ROI bounding box), and flags tracks that exit or re-enter the field of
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
    --fov-boundary      Pixel distance from image edge for FOV detection
                        (default 50).
    --max-displacement  Max px a track may travel from its start and still be
                        considered a spurious hatching artefact (default 50).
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

import numpy as np

from tracking import path_embryo_hatch_frames, path_bf_pointer, path_embryo_rois_fixed

# Tracks whose first frame is below this threshold hatched before imaging
# started and must never be associated with an embryo.
_EARLY_HATCH_FRAMES = 10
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
    'worm_id', 'track_id', 'frame_idx', 'timestamp', 'cx', 'cy', 'speed', 'occluded',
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


def _load_track_info(
    data_dir: str,
) -> tuple[dict[int, TrackInfo], dict[int, list[tuple[float, float]]]]:
    """Build TrackInfo records and position lists for every track.

    Reads ``trajectories_linked.csv`` in a single pass, returning both the
    endpoint summary (for matching/FOV logic) and the full per-track (cx, cy)
    sequence (for ROI-containment spurious detection).

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    tracks : dict[int, TrackInfo]
        Maps track_id → TrackInfo with first/last frame and centroid.
    track_positions : dict[int, list[tuple[float, float]]]
        Maps track_id → ordered list of (cx, cy) positions.
    """
    traj_path = path_trajectories_linked(data_dir)
    if not traj_path.exists():
        return {}, {}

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

    tracks: dict[int, TrackInfo] = {}
    track_positions: dict[int, list[tuple[float, float]]] = {}
    for tid, rows in by_track.items():
        rows.sort(key=lambda r: int(r['frame_idx']))
        first_row = rows[0]
        last_row  = rows[-1]
        n_frames  = int(metrics[tid]['n_frames']) if tid in metrics else len(rows)
        tracks[tid] = TrackInfo(
            track_id    = tid,
            first_frame = int(first_row['frame_idx']),
            last_frame  = int(last_row['frame_idx']),
            n_frames    = n_frames,
            first_cx    = float(first_row['cx']),
            first_cy    = float(first_row['cy']),
            last_cx     = float(last_row['cx']),
            last_cy     = float(last_row['cy']),
        )
        track_positions[tid] = [(float(r['cx']), float(r['cy'])) for r in rows]
    return tracks, track_positions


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
# Spurious-track detection by ROI containment
# ---------------------------------------------------------------------------

def _classify_spurious_by_roi(
    track_positions: dict[int, list[tuple[float, float]]],
    embryo_rois: np.ndarray,
    max_displacement: float = 50.0,
) -> dict[int, int]:
    """Classify tracks as spurious using ROI origin and net displacement.

    A track is spurious with respect to an embryo ROI if two conditions hold:

    1. Its *first* position falls inside the ROI bounding box — the ROI anchors
       which embryo the track belongs to.
    2. Its maximum displacement from that first position never exceeds
       *max_displacement* — confirming the track never truly left the embryo
       area regardless of whether individual centroids stray outside the box.

    This avoids the fragility of requiring every centroid to lie inside a fixed
    bounding box, which fails when detector centroids jitter marginally outside
    the stored ROI boundary.

    Parameters
    ----------
    track_positions : dict[int, list[tuple[float, float]]]
        Maps track_id → ordered list of (cx, cy) positions.
    embryo_rois : np.ndarray
        Shape (N, 4), each row ``[x1, y1, x2, y2]`` in full-image pixel coords.
    max_displacement : float
        Maximum distance (px) a track may travel from its first position and
        still be considered spurious (default 50).

    Returns
    -------
    dict[int, int]
        Maps track_id → roi_index for each spurious track.  The roi_index
        corresponds to the row index of the containing embryo ROI in
        *embryo_rois* and matches the embryo ``roi_id`` in ``hatch_frames.json``.
    """
    result: dict[int, int] = {}
    for tid, positions in track_positions.items():
        if not positions:
            continue
        first_cx, first_cy = positions[0]
        max_disp = max(
            ((cx - first_cx) ** 2 + (cy - first_cy) ** 2) ** 0.5
            for cx, cy in positions
        )
        if max_disp > max_displacement:
            continue
        for roi_idx, roi in enumerate(embryo_rois):
            x1, y1, x2, y2 = float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])
            if x1 <= first_cx <= x2 and y1 <= first_cy <= y2:
                result[tid] = roi_idx
                break
    return result


# ---------------------------------------------------------------------------
# Embryo → track matching
# ---------------------------------------------------------------------------

def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    """Euclidean distance between two points."""
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _has_retreat_successor(
    t: TrackInfo,
    candidates: list,
    ecx: float,
    ecy: float,
    retreat_radius: float,
) -> bool:
    """Return True if a longer, closer successor track exists after *t* ends.

    A "retreat successor" is a track that:
    - starts after *t* ends (worm retreated into egg and re-emerged),
    - has more frames than *t* (it is the more persistent hatchling), and
    - starts within *retreat_radius* of the embryo centroid.

    Parameters
    ----------
    t : TrackInfo
        Candidate track to test.
    candidates : list[TrackInfo]
        All candidate tracks for this embryo.
    ecx, ecy : float
        Embryo centroid.
    retreat_radius : float
        Maximum distance from embryo for a successor to qualify.

    Returns
    -------
    bool
    """
    return any(
        s.first_frame > t.last_frame
        and s.n_frames > t.n_frames
        and _dist(ecx, ecy, s.first_cx, s.first_cy) <= retreat_radius
        for s in candidates
        if s.track_id != t.track_id
    )


def _match_embryos_to_tracks(
    embryos: list[dict],
    tracks: dict[int, TrackInfo],
    spurious_ids: set[int],
    match_radius: float,
    hatch_window_before: int,
    hatch_window_after: int,
    retreat_radius: float,
) -> dict[int, int]:
    """Match each embryo to its primary larval track.

    Candidates must start within [hatch_f - hatch_window_before,
    hatch_f + hatch_window_after], not be a pre-imaging worm, and not enter
    from the FOV edge.  Among candidates, any track that has a longer
    successor also close to the embryo is skipped — this handles worms that
    briefly emerge and retreat back into the egg before the real hatch.

    Matching is greedy: embryos are processed in hatch-frame order and each
    track is assigned at most once.

    Parameters
    ----------
    embryos : list[dict]
        Records from hatch_frames.json.
    tracks : dict[int, TrackInfo]
        All track endpoint summaries.
    spurious_ids : set[int]
        Track IDs pre-classified as spurious (excluded from matching).
    match_radius : float
        Maximum embryo-to-track-start distance for a valid match (px).
    hatch_window_before : int
        Frames before hatching_at_frame to include as candidates.
    hatch_window_after : int
        Frames after hatching_at_frame to include as candidates.
    retreat_radius : float
        Maximum embryo distance for a successor to trigger the retreat filter.

    Returns
    -------
    dict[int, int]
        Maps embryo roi_id → primary track_id.
    """
    def _sort_key(e: dict) -> int:
        h = e.get('hatching_at_frame')
        return h if (h is not None and h >= 0) else 10_000_000

    embryos_sorted = sorted(embryos, key=_sort_key)
    available = set(tracks.keys()) - spurious_ids
    embryo_to_track: dict[int, int] = {}

    for emb in embryos_sorted:
        hatch_f = emb.get('hatching_at_frame', -1)
        if hatch_f < 0:
            continue

        ecx, ecy = float(emb['cx']), float(emb['cy'])
        lo = hatch_f - hatch_window_before
        hi = hatch_f + hatch_window_after

        candidates = [
            t for tid, t in tracks.items()
            if tid in available
            and lo <= t.first_frame <= hi
            and t.first_frame >= _EARLY_HATCH_FRAMES
            and not t.fov_return
        ]
        candidates.sort(key=lambda t: _dist(ecx, ecy, t.first_cx, t.first_cy))

        # Filter out tracks whose role as an abortive-hatch detection is
        # betrayed by a longer successor also near the embryo.
        preferred = [t for t in candidates
                     if not _has_retreat_successor(t, candidates, ecx, ecy, retreat_radius)]
        if not preferred:
            preferred = candidates  # fallback: all candidates were filtered

        for t in preferred:
            if _dist(ecx, ecy, t.first_cx, t.first_cy) <= match_radius:
                embryo_to_track[emb['roi_id']] = t.track_id
                available.discard(t.track_id)
                break

    return embryo_to_track


def _match_by_roi_origin(
    embryos: list[dict],
    tracks: dict[int, TrackInfo],
    embryo_to_track: dict[int, int],
    spurious_ids: set[int],
    embryo_rois: np.ndarray,
    hatch_window_before: int,
    hatch_window_after: int,
    match_radius: float,
    retreat_radius: float,
) -> dict[int, int]:
    """Second-pass: assign unmatched embryos to non-spurious tracks inside their ROI.

    Uses the same asymmetric temporal window and retreat-successor filter as the first pass.

    Parameters
    ----------
    embryos : list[dict]
        Records from hatch_frames.json.
    tracks : dict[int, TrackInfo]
        All track endpoint summaries.
    embryo_to_track : dict[int, int]
        Existing embryo roi_id → track_id assignments (updated in-place).
    spurious_ids : set[int]
        Track IDs pre-classified as spurious (excluded from matching).
    embryo_rois : np.ndarray
        Shape (N, 4), each row ``[x1, y1, x2, y2]``.  Row index matches roi_id.
    hatch_window_before : int
        Frames before hatching_at_frame to include as candidates.
    hatch_window_after : int
        Frames after hatching_at_frame to include as candidates.
    match_radius : float
        Maximum distance (px) from embryo centroid to track first position.

    Returns
    -------
    dict[int, int]
        The updated *embryo_to_track* mapping (same object).
    """
    already_assigned: set[int] = set(embryo_to_track.values())
    available: set[int] = set(tracks.keys()) - spurious_ids - already_assigned

    for emb in embryos:
        roi_id  = emb['roi_id']
        hatch_f = emb.get('hatching_at_frame', -1)
        if roi_id in embryo_to_track:
            continue
        if roi_id >= len(embryo_rois):
            continue
        if hatch_f < 0:
            continue

        x1, y1, x2, y2 = (float(v) for v in embryo_rois[roi_id])
        ecx, ecy = float(emb['cx']), float(emb['cy'])
        lo = hatch_f - hatch_window_before
        hi = hatch_f + hatch_window_after

        candidates = [
            tracks[tid] for tid in available
            if tracks[tid].first_frame >= _EARLY_HATCH_FRAMES
            and not tracks[tid].fov_return
            and lo <= tracks[tid].first_frame <= hi
            and _dist(ecx, ecy, tracks[tid].first_cx, tracks[tid].first_cy) <= match_radius
            and x1 <= tracks[tid].first_cx <= x2
            and y1 <= tracks[tid].first_cy <= y2
        ]
        if not candidates:
            continue

        candidates.sort(key=lambda t: _dist(ecx, ecy, t.first_cx, t.first_cy))
        preferred = [t for t in candidates
                     if not _has_retreat_successor(t, candidates, ecx, ecy, retreat_radius)]
        best = (preferred or candidates)[0]
        embryo_to_track[roi_id] = best.track_id
        available.discard(best.track_id)

    return embryo_to_track


# ---------------------------------------------------------------------------
# Worm record assembly
# ---------------------------------------------------------------------------

def _build_worm_records(
    embryos: list[dict],
    tracks: dict[int, TrackInfo],
    embryo_to_track: dict[int, int],
    spurious_ids: set[int],
    track_to_roi: Optional[dict[int, int]] = None,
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
    track_to_roi : dict[int, int] or None
        Maps spurious track_id → embryo roi_index (from
        ``_classify_spurious_by_roi``).  Used to count spurious tracks per
        embryo.  When *None*, all per-embryo spurious counts are 0.

    Returns
    -------
    worm_records : list[WormRecord]
    track_to_worm : dict[int, int]
        Maps track_id → worm_id for writing worm_tracks.csv.
    """
    track_to_worm: dict[int, int] = {}
    worm_records:  list[WormRecord] = []
    assigned_tracks: set[int] = set()
    worm_id = 1

    # Count spurious tracks per embryo roi_id using the ROI-containment mapping.
    spurious_per_embryo: dict[int, int] = defaultdict(int)
    if track_to_roi:
        for tid in spurious_ids:
            roi_idx = track_to_roi.get(tid)
            if roi_idx is not None:
                spurious_per_embryo[roi_idx] += 1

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
                'track_id':  tid,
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
        '--retreat-radius', type=float, default=25.0, dest='retreat_radius',
        help='Max embryo distance (px) for a successor track to trigger the retreat filter '
             '(default: 25); a short track is skipped when a longer track also within this '
             'radius starts after it ends, indicating the worm retreated into the egg',
    )
    parser.add_argument(
        '--hatch-window-before', type=int, default=50, dest='hatch_window_before',
        help='Frames before hatch event to search for candidates (default: 50)',
    )
    parser.add_argument(
        '--hatch-window-after', type=int, default=600, dest='hatch_window_after',
        help='Frames after hatch event to search for candidates (default: 600); '
             'large to handle worms that retreat into the egg and hatch fully later',
    )
    parser.add_argument(
        '--fov-boundary', type=int, default=50,
        help='Pixel distance from image edge for FOV detection (default: 50)',
    )
    parser.add_argument(
        '--max-displacement', type=float, default=50.0,
        help='Max px a track may travel from its start to be classified spurious (default: 50)',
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

    # Load track endpoint summaries and per-track position lists.
    print("Loading track info from trajectories_linked.csv ...")
    tracks, track_positions = _load_track_info(data_dir)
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

    # Spurious-track detection by ROI containment.
    track_to_roi: dict[int, int] = {}
    embryo_rois_path = path_embryo_rois_fixed(data_dir)
    if embryo_rois_path.exists():
        embryo_rois = np.load(embryo_rois_path)
        track_to_roi = _classify_spurious_by_roi(track_positions, embryo_rois, args.max_displacement)
        print(f"  {len(track_to_roi)} spurious tracks (contained within embryo ROIs)")
    else:
        print("  rois_fixed.npy not found; skipping ROI-containment spurious detection",
              file=sys.stderr)

    spurious_ids: set[int] = set(track_to_roi.keys())

    # Embryo → track matching.
    embryo_to_track: dict[int, int] = {}
    if embryos:
        print("Matching embryos to tracks ...")
        embryo_to_track = _match_embryos_to_tracks(
            embryos, tracks,
            spurious_ids        = spurious_ids,
            match_radius        = args.match_radius,
            hatch_window_before = args.hatch_window_before,
            hatch_window_after  = args.hatch_window_after,
            retreat_radius      = args.retreat_radius,
        )
        print(f"  {len(embryo_to_track)} embryo→track matches (centroid/hatch-window pass)")

        # Second pass: unmatched embryos whose ROI contains a track origin.
        if embryo_rois_path.exists():
            _match_by_roi_origin(
                embryos, tracks, embryo_to_track, spurious_ids, embryo_rois,
                hatch_window_before = args.hatch_window_before,
                hatch_window_after  = args.hatch_window_after,
                match_radius        = args.match_radius,
                retreat_radius      = args.retreat_radius,
            )
            print(f"  {len(embryo_to_track)} embryo→track matches (after ROI-origin pass)")

        for roi_id, tid in sorted(embryo_to_track.items()):
            print(f"    embryo {roi_id} → track {tid}")

    # Build worm records and track→worm mapping.
    worm_records, track_to_worm = _build_worm_records(
        embryos, tracks, embryo_to_track, spurious_ids, track_to_roi,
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
