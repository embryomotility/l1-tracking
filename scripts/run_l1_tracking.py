#!/usr/bin/env python3
"""
@name: run_l1_tracking.py
@description: Tracks C. elegans L1 larvae from pre-computed per-frame
segmentations (masks + labels arrays). Uses DetectionParser and the
Kalman-filter multi-target Tracker to link detections across frames,
then writes four output CSVs and a validation image.

Outputs (written to <data_dir>/processing/)
-------------------------------------------
trajectories.csv : centroid, speed, and occluded flag per track per frame
skeletons.csv    : ordered skeleton point coordinates per track per frame
metrics.csv      : per-track summary on clean (non-occluded) frames only
occlusions.csv   : collision events with frame index and involved track IDs

Modes
-----
run      : Run tracking and save all outputs.
validate : Regenerate the validation image from saved trajectories.

Usage
-----
    python run_l1_tracking.py -m run -d <data_dir> [options]

    python run_l1_tracking.py -m validate -d <data_dir>

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import os
import csv
import json
import argparse
import shutil
from collections import defaultdict
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging
import time

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Allow running from the repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_larval_masks, path_embryo_masks
from tracking.tracker import DetectionParser, Tracker
from tracking.aux import (
    setup_logging,
    path_trajectories,
    path_trajectories_linked,
    path_skeletons_csv,
    path_skeletons_linked,
    path_metrics,
    path_metrics_linked,
    path_occlusions,
    path_validation_tracking,
)

# Trajectory CSV columns written to disk (skeleton/tips are handled separately)
_TRAJ_FIELDS = ['track_id', 'frame_idx', 'timestamp', 'cx', 'cy', 'speed', 'occluded']
_SKEL_FIELDS = ['track_id', 'frame_idx', 'timestamp', 'point_idx', 'skel_row', 'skel_col', 'arc_length']
_OCC_FIELDS  = ['frame_idx', 'timestamp', 'track_ids', 'cx', 'cy']
_MET_FIELDS  = ['track_id', 'first_frame', 'last_frame', 'n_frames', 'n_frames_clean',
                'mean_speed', 'std_speed', 'total_distance', 'speed_unit']


def run(
        data_dir: str,
        max_dist: float = 80.0,
        max_missed: int = 10,
        min_hits: int = 3,
        area_ratio: float = 1.5,
        area_weight: float = 0.0,
        dt: float = 5.0,
        px_um: Optional[float] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run L1 tracking and save trajectories, skeletons, metrics, and occlusions.

    Tracking is anchored to frame 0: all embryo and larval detections at
    frame 0 are used to initialize one confirmed track per organism.
    Subsequent frames match existing tracks using combined embryo + larval
    detector output, so each organism is followed through its full lifecycle
    (embryo → hatching → free-moving larva).  Tracks end when a worm leaves
    the field of view (missed > max_missed).

    Parameters
    ----------
    data_dir : str
        Root data directory.  Embryo masks are read from
        ``processing/embryo/masks/`` and larval masks from
        ``processing/larval/masks/``.
    max_dist : float
        Maximum centroid-to-centroid distance (pixels) for a valid
        track-detection assignment.  At ~0.67 µm/px and 5 s/frame,
        80 px covers ~500 µm/min top worm speed.  Defaults to 80.
    max_missed : int
        Tracks exceeding this many consecutive missed frames are pruned
        (worm has left the FOV).  Defaults to 10.
    min_hits : int
        Consecutive matched frames required before a post-frame-0 spawned
        track is emitted.  Frame-0 tracks bypass this gate.  Defaults to 3.
    area_ratio : float
        Occlusion detection sensitivity.  Defaults to 1.5.
    area_weight : float
        Weight for the area-similarity penalty in the assignment cost matrix.
        0.0 disables it (default).  Values of 5–10 add a soft bias against
        matching detections with areas far from a track's rolling mean.
    dt : float
        Frame-to-frame time step in seconds.  Defaults to 5.0.
    px_um : float, optional
        Pixels-per-micron conversion factor for metrics.csv.
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'l1-tracking')

    # Use larval masks directory to enumerate frames (both detectors share the
    # same frame indices).
    larval_dir = path_larval_masks(0, data_dir).parent
    larval_files = sorted(larval_dir.glob('masks_*.json'))
    n_frames = len(larval_files)

    if n_frames == 0:
        logger.error(f'No larval mask files found in {larval_dir}')
        return

    logger.info(f'Found {n_frames} frames in {larval_dir}')

    parser = DetectionParser(larva_label=1)
    tracker = Tracker(
        max_dist=max_dist,
        max_missed=max_missed,
        min_hits=min_hits,
        area_ratio=area_ratio,
        area_weight=area_weight,
        dt=dt,
    )

    all_traj_rows: list[dict] = []
    all_occ_rows: list[dict]  = []
    all_skel_rows: list[dict] = []

    def _load_combined(frame_idx: int) -> list:
        """Load and merge embryo + larval detections for *frame_idx*."""
        emb_path  = path_embryo_masks(frame_idx, data_dir)
        larv_path = path_larval_masks(frame_idx, data_dir)
        _empty = {"boxes": [], "labels": [], "masks": []}
        emb_payload  = json.loads(emb_path.read_text())  if emb_path.exists()  else _empty
        larv_payload = json.loads(larv_path.read_text()) if larv_path.exists() else _empty
        return parser.parse_combined(emb_payload, larv_payload)

    logger.info('Initializing tracks from frame 0 (embryo + larval detections)...')
    frame0_dets = _load_combined(0)
    traj_rows   = tracker.initialize(0, frame0_dets, timestamp=0.0)
    logger.info(f'  Initialized {len(tracker.tracks)} tracks from {len(frame0_dets)} frame-0 detections')
    all_traj_rows.extend(traj_rows)
    _accumulate_skels(traj_rows, all_skel_rows)

    logger.info('Starting tracking...')
    t0 = time.perf_counter()

    for frame_idx in tqdm(range(1, n_frames), desc='Tracking frames'):
        detections = _load_combined(frame_idx)
        traj_rows, occ_rows = tracker.update(
            frame_idx, detections, timestamp=float(frame_idx) * dt
        )

        all_traj_rows.extend(traj_rows)
        all_occ_rows.extend(occ_rows)
        _accumulate_skels(traj_rows, all_skel_rows)

    elapsed = time.perf_counter() - t0
    logger.info(f'Tracking complete in {elapsed:.4f} seconds')
    logger.info(f'  Active tracks  : {len(tracker.tracks)}')
    logger.info(f'  Trajectory rows: {len(all_traj_rows)}')
    logger.info(f'  Occlusion events: {len(all_occ_rows)}')

    _write_trajectories(all_traj_rows, path_trajectories(data_dir))
    logger.info(f'Saved trajectories to {path_trajectories(data_dir)}')

    _write_skeletons(all_skel_rows, path_skeletons_csv(data_dir))
    logger.info(f'Saved skeletons to {path_skeletons_csv(data_dir)}')

    _write_occlusions(all_occ_rows, path_occlusions(data_dir))
    logger.info(f'Saved occlusions to {path_occlusions(data_dir)}')

    _write_metrics(all_traj_rows, path_metrics(data_dir), dt=dt, px_um=px_um)
    logger.info(f'Saved metrics to {path_metrics(data_dir)}')

    _plot_tracking_validation(path_trajectories(data_dir),
                              path_validation_tracking(data_dir),
                              n_frames=n_frames)
    logger.info(f'Saved validation to {path_validation_tracking(data_dir)}')

    shutil.copy(path_trajectories(data_dir),  path_trajectories_linked(data_dir))
    shutil.copy(path_skeletons_csv(data_dir), path_skeletons_linked(data_dir))
    shutil.copy(path_metrics(data_dir),       path_metrics_linked(data_dir))
    logger.info('Copied tracker outputs to *_linked.csv working copies')


def validate(
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Regenerate the tracking validation image from saved trajectories.

    Parameters
    ----------
    data_dir : str
        Root data directory containing a previously saved trajectories.csv.
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'l1-tracking')

    traj_path = path_trajectories(data_dir)
    plot_path = path_validation_tracking(data_dir)
    _plot_tracking_validation(traj_path, plot_path)
    logger.info(f'Saved validation to {plot_path}')


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _accumulate_skels(traj_rows: list[dict], sink: list[dict]) -> None:
    """Append per-point skeleton rows from *traj_rows* into *sink*.

    Parameters
    ----------
    traj_rows : list[dict]
        Trajectory rows as returned by ``Tracker.update()`` or
        ``Tracker.initialize()``.
    sink : list[dict]
        Accumulator list to extend in place.
    """
    for row in traj_rows:
        skel = row['skeleton']
        if skel.shape[0] == 0:
            continue
        arc = row['arc_length']
        for pt_idx, (skel_r, skel_c) in enumerate(skel):
            sink.append({
                'track_id':   row['track_id'],
                'frame_idx':  row['frame_idx'],
                'timestamp':  row['timestamp'],
                'point_idx':  pt_idx,
                'skel_row':   int(skel_r),
                'skel_col':   int(skel_c),
                'arc_length': arc,
            })


def _write_trajectories(rows: list[dict], out_path: Path) -> None:
    """Write trajectory rows to *out_path*, keeping only the CSV-safe fields.

    Parameters
    ----------
    rows : list[dict]
        Trajectory rows as returned by ``Tracker.update()``.
    out_path : Path
        Destination CSV file path.
    """
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_TRAJ_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in _TRAJ_FIELDS})


def _write_skeletons(rows: list[dict], out_path: Path) -> None:
    """Write per-track-frame skeleton point rows to *out_path*.

    Parameters
    ----------
    rows : list[dict]
        Skeleton rows accumulated during the tracking loop.
    out_path : Path
        Destination CSV file path.
    """
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_SKEL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_occlusions(rows: list[dict], out_path: Path) -> None:
    """Write collision-event rows to *out_path*.

    ``track_ids`` is serialised as a comma-separated string within the cell.

    Parameters
    ----------
    rows : list[dict]
        Occlusion rows as returned by ``Tracker.update()``.
    out_path : Path
        Destination CSV file path.
    """
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_OCC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'frame_idx': row['frame_idx'],
                'timestamp': row['timestamp'],
                'track_ids': ','.join(str(tid) for tid in row['track_ids']),
                'cx': row['cx'],
                'cy': row['cy'],
            })


def _write_metrics(
        traj_rows: list[dict],
        out_path: Path,
        dt: float = 5.0,
        px_um: Optional[float] = None,
) -> None:
    """Compute per-track summary statistics and write to *out_path*.

    Statistics are computed on clean (non-occluded) frames only.

    Parameters
    ----------
    traj_rows : list[dict]
        All trajectory rows accumulated over all frames.
    out_path : Path
        Destination CSV file path.
    dt : float
        Frame time step in seconds; used to convert speed to distance.
    px_um : float, optional
        Pixels-per-micron factor.  When given speeds are in µm/s, distances
        in µm.  When ``None`` the raw pixel units are preserved.
    """
    speed_scale = px_um if px_um is not None else 1.0
    speed_unit  = 'um/s' if px_um is not None else 'px/s'

    by_track: dict[int, list[dict]] = defaultdict(list)
    for row in traj_rows:
        by_track[row['track_id']].append(row)

    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_MET_FIELDS)
        writer.writeheader()

        for track_id in sorted(by_track):
            rows  = by_track[track_id]
            clean = [r for r in rows if not r['occluded']]

            first_frame = min(r['frame_idx'] for r in rows)
            last_frame  = max(r['frame_idx'] for r in rows)

            if clean:
                speeds      = [r['speed'] * speed_scale for r in clean]
                mean_speed  = float(np.mean(speeds))
                std_speed   = float(np.std(speeds))
                total_dist  = float(np.sum(speeds)) * dt
            else:
                mean_speed = std_speed = total_dist = 0.0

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


# ---------------------------------------------------------------------------
# Validation plot
# ---------------------------------------------------------------------------

def _plot_tracking_validation(
        traj_path: Path,
        plot_path: Path,
        n_frames: Optional[int] = None,
) -> None:
    """Plot 2-D trajectories coloured by track ID and save to *plot_path*.

    Each track is drawn as a line; the first point is marked with a circle
    and the last with a square.  The y-axis is inverted to match image
    coordinates (row 0 at top).

    Parameters
    ----------
    traj_path : Path
        Path to a previously written trajectories.csv.
    plot_path : Path
        Destination image file path.
    n_frames : int, optional
        Total frame count; included in the figure title when provided.
    """
    with open(traj_path, newline='') as f:
        rows = list(csv.DictReader(f))

    tracks: dict[int, list] = defaultdict(list)
    for row in rows:
        tracks[int(row['track_id'])].append((float(row['cx']), float(row['cy'])))

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap      = plt.get_cmap('tab20')
    track_ids = sorted(tracks)

    for i, tid in enumerate(track_ids):
        pts   = np.array(tracks[tid])
        color = cmap(i % 20)
        ax.plot(pts[:, 0], pts[:, 1], '-', color=color, linewidth=0.8, alpha=0.7)
        ax.plot(pts[0, 0],  pts[0, 1],  'o', color=color, markersize=4)
        ax.plot(pts[-1, 0], pts[-1, 1], 's', color=color, markersize=4)
        ax.text(pts[0, 0], pts[0, 1], str(tid), fontsize=6, color=color)

    title = f'L1 Trajectories — {len(track_ids)} tracks'
    if n_frames is not None:
        title += f', {n_frames} frames'
    ax.set_title(title, fontsize=12)
    ax.set_xlabel('x (pixels)')
    ax.set_ylabel('y (pixels)')
    ax.invert_yaxis()
    ax.set_aspect('equal')
    plt.tight_layout()

    Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__], isfunction)
             if not name.startswith('_')}

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument('-m', '--mode',
                        choices=list(MODES.keys()),
                        required=True,
                        help='Function to call')

    parser.add_argument('-d', '--data_dir',
                        dest='data_dir',
                        required=True,
                        help='Root data directory (mask/label files read from here)')

    parser.add_argument('--max_dist',
                        dest='max_dist',
                        type=float,
                        default=80.0,
                        help='Max assignment distance in pixels (default: 80.0)')

    parser.add_argument('--max_missed',
                        dest='max_missed',
                        type=int,
                        default=10,
                        help='Consecutive missed frames before track is pruned (default: 10)')

    parser.add_argument('--min_hits',
                        dest='min_hits',
                        type=int,
                        default=3,
                        help='Consecutive hits required to confirm a new track (default: 3)')

    parser.add_argument('--area_ratio',
                        dest='area_ratio',
                        type=float,
                        default=1.5,
                        help='Occlusion area-size sensitivity (default: 1.5)')

    parser.add_argument('--area_weight',
                        dest='area_weight',
                        type=float,
                        default=0.0,
                        help='Area-similarity penalty weight in assignment cost (default: 0.0, disabled)')

    parser.add_argument('--dt',
                        dest='dt',
                        type=float,
                        default=5.0,
                        help='Frame time step in seconds (default: 5.0)')

    parser.add_argument('--px_um',
                        dest='px_um',
                        type=float,
                        default=None,
                        help='Pixels per micron conversion factor (optional)')

    parser.add_argument('--larva_label',
                        dest='larva_label',
                        type=int,
                        default=1,
                        help='Label value identifying larvae in segmentation arrays (default: 1)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
