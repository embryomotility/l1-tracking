#!/usr/bin/env python3
"""
Validation plot for worm track aggregation.

For every worm that has an embryo association or is pre-existing, draws a
subplot showing the full (cx, cy) trajectory coloured by time (earlier points
are darker, later points are brighter).  Each panel title reports the worm ID,
embryo assignment, and track duration in minutes.

Output
------
    <data_dir>/validation/worm_tracks.svg

Usage
-----
    python scripts/validate_worm_tracks.py -d <data_dir>
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.aux import (
    path_bf_pointer,
    path_tracklet_links,
    path_worm_index,
    path_worm_tracks,
    path_worm_tracks_assigned_csv,
    path_validation_worm_tracks,
)
from pipemanager.imgstruct import NDTiffGrid

# Frames are acquired every 5 seconds.
_FRAME_INTERVAL_S = 5.0


def _load_link_expansion(data_dir: str) -> dict[int, list[int]]:
    """Build a mapping from canonical track_id to all original track_ids in its group.

    Reads tracklet_links.json and replicates the union-find used by
    apply_tracklet_links.py (from_id is always the canonical root).  Returns a
    dict that maps every canonical ID to a sorted list of all IDs merged into
    it (including itself).  Track IDs that were never linked appear only if
    they are looked up explicitly; they are not pre-populated.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    dict[int, list[int]]
        canonical_id → sorted list of all constituent original track_ids.
    """
    p = path_tracklet_links(data_dir)
    if not p.exists():
        return {}

    with open(p) as fh:
        data = json.load(fh)
    links: list[tuple[int, int]] = [
        (int(lnk['from_id']), int(lnk['to_id']))
        for lnk in data.get('links', [])
    ]

    # Union-find: from_id is always the canonical root.
    parent: dict[int, int] = {}

    def _ensure(x: int) -> None:
        if x not in parent:
            parent[x] = x

    def _find(x: int) -> int:
        _ensure(x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra  # keep a's root canonical

    for from_id, to_id in links:
        _union(from_id, to_id)

    # Build inverse: canonical → {all members}.
    groups: dict[int, set[int]] = {}
    for tid in parent:
        root = _find(tid)
        groups.setdefault(root, set()).add(tid)

    return {root: sorted(members) for root, members in groups.items()}


def _load_worm_index(data_dir: str) -> list[dict]:
    """Load worm_index.csv.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list[dict]
        One dict per row with string-typed values.
    """
    p = path_worm_index(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"worm_index.csv not found: {p}")
    with open(p, newline='') as fh:
        return list(csv.DictReader(fh))


def _load_worm_tracks(data_dir: str) -> tuple[dict[int, list[dict]], dict[int, list[int]]]:
    """Load manually-assigned worm tracks, falling back to the auto-generated CSV.

    Prefers ``worm_tracks_assigned.csv`` (output of the viewer) over
    ``worm_tracks.csv`` (output of aggregate_embryo_tracks) so the validation
    reflects the curator's manual assignments.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple[dict[int, list[dict]], dict[int, list[int]]]
        - Maps worm_id → list of row dicts sorted by frame_idx.
        - Maps worm_id → sorted list of unique track_ids.
    """
    assigned = path_worm_tracks_assigned_csv(data_dir)
    p = assigned if assigned.exists() else path_worm_tracks(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"Neither worm_tracks_assigned.csv nor worm_tracks.csv found in {data_dir}")
    print(f"  Loading trajectories from {p.name}")
    grouped: dict[int, list[dict]] = {}
    track_ids: dict[int, set[int]] = {}
    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            wid = int(row['worm_id'])
            grouped.setdefault(wid, []).append(row)
            if 'track_id' in row:
                track_ids.setdefault(wid, set()).add(int(row['track_id']))
    for rows in grouped.values():
        rows.sort(key=lambda r: int(r['frame_idx']))
    sorted_tids: dict[int, list[int]] = {
        wid: sorted(tids) for wid, tids in track_ids.items()
    }
    return grouped, sorted_tids


def _duration_min(row: dict, tracks: dict[int, list[dict]]) -> Optional[float]:
    """Return post-hatch duration in minutes for a worm index row.

    For embryo-matched worms, duration is measured from hatch to the last
    tracked frame.  For pre-existing worms it spans the full track.  Returns
    None if the worm has no trajectory data.

    Parameters
    ----------
    row : dict
        One row from worm_index.csv.
    tracks : dict[int, list[dict]]
        Per-worm trajectory rows from worm_tracks.csv.

    Returns
    -------
    float or None
        Duration in minutes.
    """
    wid = int(row['worm_id'])
    wrows = tracks.get(wid)
    if not wrows:
        return None

    hatch_f = int(row['hatch_frame'])
    if hatch_f >= 0:
        start_f = hatch_f
    else:
        start_f = int(wrows[0]['frame_idx'])

    end_f = int(wrows[-1]['frame_idx'])
    return (end_f - start_f) * _FRAME_INTERVAL_S / 60.0


def _dispersal_time_min(
    row: dict,
    tracks: dict[int, list[dict]],
    dispersal_px: float = 80.0,
) -> Optional[tuple[float, float, float]]:
    """Return dispersal info for a worm index row.

    For embryo-matched worms the reference point is the embryo centroid.
    For pre-existing worms (no embryo association) the reference point is the
    worm's first tracked position.  Dispersal time is the duration from the
    first frame at which the worm centroid exceeds *dispersal_px* pixels from
    the reference point to the last tracked frame.

    Parameters
    ----------
    row : dict
        One row from worm_index.csv.
    tracks : dict[int, list[dict]]
        Per-worm trajectory rows from worm_tracks.csv.
    dispersal_px : float
        Distance threshold in pixels.

    Returns
    -------
    tuple[float, float, float] or None
        ``(dispersal_time_min, cx, cy)`` where ``cx, cy`` is the worm
        centroid at the dispersal frame, or None if the threshold is never
        reached or trajectory data are missing.
    """
    wid = int(row['worm_id'])
    wrows = tracks.get(wid)
    if not wrows:
        return None

    ecx = float(row['embryo_cx'])
    ecy = float(row['embryo_cy'])
    if ecx >= 0 and ecy >= 0:
        ref_x, ref_y = ecx, ecy
    else:
        # Pre-existing worm: use initial tracked position as reference.
        ref_x = float(wrows[0]['cx'])
        ref_y = float(wrows[0]['cy'])

    end_f = int(wrows[-1]['frame_idx'])
    for r in wrows:
        dx = float(r['cx']) - ref_x
        dy = float(r['cy']) - ref_y
        if math.hypot(dx, dy) > dispersal_px:
            dispersal_f = int(r['frame_idx'])
            disp_min = (end_f - dispersal_f) * _FRAME_INTERVAL_S / 60.0
            return (disp_min, float(r['cx']), float(r['cy']))

    return None


def _make_title(row: dict, dur: Optional[float], disp: Optional[float],
                track_ids: Optional[list[int]]) -> str:
    """Build a compact subplot title.

    Parameters
    ----------
    row : dict
        One row from worm_index.csv.
    dur : float or None
        Post-hatch duration in minutes.
    disp : float or None
        Dispersal time in minutes (time from first >80 px departure to end).
    track_ids : list[int] or None
        All tracker track IDs aggregated into this worm; None if unavailable.

    Returns
    -------
    str
    """
    wid = int(row['worm_id'])
    eid = int(row['embryo_id'])
    pre = int(row['pre_existing'])

    if pre:
        label = f"Worm {wid} (pre-existing)"
    elif eid >= 0:
        label = f"Worm {wid} (E{eid})"
    else:
        label = f"Worm {wid}"

    if track_ids:
        label += "\nT" + ",".join(str(t) for t in track_ids)
    else:
        tid = int(row['primary_track_id'])
        label += f"\nT{tid}" if tid >= 0 else "\nT—"

    dur_str = f"{dur:.1f}" if dur is not None else "—"
    disp_str = f"{disp:.1f}" if disp is not None else "—"
    label += f"\npost-hatch: {dur_str} min  dispersal: {disp_str} min"
    return label


def validate_worm_tracks(data_dir: str) -> None:
    """Generate and save the per-worm trajectory validation figure.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    """
    index_rows = _load_worm_index(data_dir)
    tracks, worm_track_ids = _load_worm_tracks(data_dir)
    link_expansion = _load_link_expansion(data_dir)

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    img_h, img_w = grid.array_shape()

    # Keep only embryo-associated and pre-existing worms.
    plot_rows = [
        r for r in index_rows
        if int(r['embryo_id']) >= 0 or int(r['pre_existing'])
    ]

    if not plot_rows:
        print("No embryo-associated or pre-existing worms found; nothing to plot.",
              file=sys.stderr)
        return

    n = len(plot_rows)
    ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)

    aspect = img_w / img_h
    panel_h = 3.0
    panel_w = panel_h * aspect
    fig_w = panel_w * ncols + 1.5  # extra for colorbar
    fig_h = panel_h * nrows + 0.5
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    cmap = cm.get_cmap('plasma')

    for ax, row in zip(axes_flat, plot_rows):
        wid = int(row['worm_id'])
        wrows = tracks.get(wid, [])
        dur = _duration_min(row, tracks)
        disp_result = _dispersal_time_min(row, tracks)
        disp_min = disp_result[0] if disp_result is not None else None
        disp_cx, disp_cy = (disp_result[1], disp_result[2]) if disp_result is not None else (None, None)
        # Expand each canonical track_id to all original IDs that were linked into it.
        canonical_tids = worm_track_ids.get(wid) or []
        all_tids: list[int] = sorted({
            orig
            for ctid in canonical_tids
            for orig in link_expansion.get(ctid, [ctid])
        }) or None
        title = _make_title(row, dur, disp_min, all_tids)

        if wrows:
            frames = np.array([int(r['frame_idx']) for r in wrows], dtype=float)
            cx = np.array([float(r['cx']) for r in wrows])
            cy = np.array([float(r['cy']) for r in wrows])

            # Normalise frame index to [0, 1] so colour encodes relative time.
            t_norm = (frames - frames.min()) / max(frames.max() - frames.min(), 1.0)
            colors = cmap(t_norm)

            ax.scatter(cx, cy, c=colors, s=4, linewidths=0)
            # Mark start (circle) and end (cross).
            ax.plot(cx[0], cy[0], 'o', color='white', markersize=5,
                    markeredgecolor='black', markeredgewidth=0.8, zorder=5)
            ax.plot(cx[-1], cy[-1], 'x', color='red', markersize=6,
                    markeredgewidth=1.2, zorder=5)
            # Mark dispersal onset (diamond).
            if disp_cx is not None:
                ax.plot(disp_cx, disp_cy, 'D', color='yellow', markersize=5,
                        markeredgecolor='black', markeredgewidth=0.6, zorder=5)

        # Embryo centroid if available.
        ecx = float(row['embryo_cx'])
        ecy = float(row['embryo_cy'])
        if ecx >= 0 and ecy >= 0:
            ax.plot(ecx, ecy, '*', color='cyan', markersize=8,
                    markeredgecolor='black', markeredgewidth=0.5, zorder=6)

        ax.set_xlim(0, img_w)
        ax.set_ylim(img_h, 0)  # origin top-left, y increases downward
        ax.set_title(title, fontsize=8)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused axes.
    for ax in axes_flat[len(plot_rows):]:
        ax.set_visible(False)

    fig.suptitle('Worm trajectories (brighter = later)', fontsize=10)
    fig.tight_layout(rect=[0, 0, 0.92, 1.0])

    # Shared colorbar in the reserved right margin.
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label('Relative time (0=start, 1=end)', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    out_path = path_validation_worm_tracks(data_dir)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '-d', '--data-dir', dest='data_dir', required=True,
        help='Root data directory',
    )
    args = parser.parse_args()
    validate_worm_tracks(args.data_dir)


if __name__ == '__main__':
    main()
