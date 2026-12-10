#!/usr/bin/env python3
"""
Worm-centered interactive track assignment viewer.

Cycle through known worms (h / l) and click the correct detection at each
frame to assign it to that worm.  Assignments are stored in a dense
(W, T, 3) numpy array — worm_tracks.npy — where each cell holds
[track_id, cx, cy] (-1 if unassigned).

Run scripts/migrate_worm_tracks.py first to seed the array from existing
tracklet_links / tracklet_swaps corrections.

Usage
-----
    python viewer/assign_worm_tracks.py -d <data_dir>
        [--display-max 1800] [--zoom 1.0] [--start-worm 1]

Keybindings
-----------
    j / k       prev / next frame
    J / K       prev / next frame ×100
    h / l       prev / next worm  (jumps to first_larval_frame)
    [ / ]       jump to first / last assigned frame for current worm
    { / }       jump to first_larval_frame / last_larval_frame
    f           fill forward from current frame (unassigned gaps only)
    b           fill backward from current frame (unassigned gaps only)
    F           fill forward + backward (full track extent, gaps only)
    g           switch track forward — overwrite all frames ahead with current track
    x           clear current frame assignment
    X           clear all assignments for current worm
    D           clear all assignments from current frame forward
    Z           delete current worm (marks as spurious; undoable)
    u           undo last single-frame click
    U           undo last fill batch
    r           toggle ROI overlay
    t           toggle track overlay
    e           toggle embryo marker
    a           toggle show-all-worms overlay
    v           plot trajectory for current worm (matplotlib popup)
    s           save worm_tracks.npy + companion CSV
    q / Esc     quit (auto-saves if dirty)
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_bf_pointer
from tracking.aux import (
    path_trajectories_linked,
    path_worm_index,
    path_worm_tracks_npy,
    path_worm_tracks_ids,
    path_worm_tracks_assigned_csv,
    path_deleted_worms,
)
from tracking.detection import decode_masks, tighten_boxes
from pipemanager.imgstruct import NDTiffGrid

from viewer.tracks import (
    FrameReader,
    _normalize_frame,
    _load_detections,
    _draw_detections,
    DISPLAY_MAX,
    INFO_PANEL_HEIGHT,
    KEYMAP_HEIGHT,
    FONT,
    FONT_SCALE,
    FONT_THICKNESS,
    COLOR_BG,
    COLOR_TEXT,
    COLOR_KEYMAP_BG,
    _TRACK_COLORS,
    _TRAIL_LEN,
)

# ---------------------------------------------------------------------------
# Keybindings
# ---------------------------------------------------------------------------
KEY_QUIT          = ord('q')
KEY_PREV_FRAME    = ord('j')
KEY_NEXT_FRAME    = ord('k')
KEY_PREV_100      = ord('J')
KEY_NEXT_100      = ord('K')
KEY_PREV_100_ALT = ord(",")  # Shift is not reported by the Qt backend
KEY_NEXT_100_ALT = ord(".")
KEY_PREV_WORM     = ord('h')
KEY_NEXT_WORM     = ord('l')
KEY_FIRST_ASSIGNED = ord('[')
KEY_LAST_ASSIGNED  = ord(']')
KEY_FIRST_LARVAL   = ord('{')
KEY_LAST_LARVAL    = ord('}')
KEY_FILL_FORWARD  = ord('f')
KEY_FILL_BACKWARD = ord('b')
KEY_FILL_FULL     = ord('F')
KEY_SWITCH_TRACK  = ord('g')
KEY_CLEAR_FRAME   = ord('x')
KEY_CLEAR_WORM    = ord('X')
KEY_CLEAR_FORWARD = ord('D')
KEY_UNDO_CLICK    = ord('u')
KEY_UNDO_FILL     = ord('U')
KEY_TOGGLE_ROIS   = ord('r')
KEY_TOGGLE_TRACKS = ord('t')
KEY_TOGGLE_EMBRYO = ord('e')
KEY_TOGGLE_ALL    = ord('a')
KEY_VIEW_TRAJ     = ord('v')
KEY_DELETE_WORM   = ord('Z')
KEY_SAVE          = ord('s')

KEYMAP_LABEL = (
    "j/k: frame±1  ,/.: ±100  h/l: worm  [/]: first/last assigned  {/}: larval span  "
    "f/b: fill fwd/bwd  F: fill all  g: switch track fwd  x: clear frame  X: clear worm  D: clear fwd  Z: delete worm  "
    "u/U: undo  r: ROIs  t: tracks  e: embryo  a: all worms  v: traj  s: save  q: quit"
)

_SNAP_RADIUS_PX  = 20
_SIDE_PANEL_W    = 260

# Colors (BGR)
_COLOR_ASSIGNED_RING = (200, 0, 200)    # magenta — current worm's assigned track
_COLOR_EMBRYO_OK     = (255, 255, 0)    # cyan — worm has assignment at this frame
_COLOR_EMBRYO_MISS   = (0, 0, 200)      # red — worm unassigned at this frame
_COLOR_OTHER_WORM    = (80, 200, 80)    # muted green — other worms' assignments


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class WormAssignState:
    """Mutable viewer state."""
    worm_tracks: np.ndarray             # (W, T, 3) float32
    worm_idx: int                       # 0-based index into worms list
    worms: list                         # rows from worm_index.csv, sorted by worm_id
    active_worm_indices: list           # indices into worms with valid embryo (one per embryo)
    deleted_worm_indices: set = field(default_factory=set)  # w_idx values the user has deleted
    dirty: bool = False
    needs_redraw: bool = False
    show_rois: bool = True
    show_tracks: bool = True
    show_embryo: bool = True
    show_all_worms: bool = False
    # undo_stack entries: either a single (w_idx, frame, old_val) tuple
    # or a list of such tuples (fill batch).
    undo_stack: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Trajectory loader
# ---------------------------------------------------------------------------

def _load_trajectories(
    data_dir: str,
) -> tuple[dict, dict]:
    """Load trajectories_linked.csv into per-frame and per-track lookups.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple of (by_frame, by_track)
        by_frame: frame_idx → list of (track_id, cx, cy, occluded)
        by_track: track_id → sorted list of (frame_idx, cx, cy)
    """
    traj_path = path_trajectories_linked(data_dir)
    by_frame: dict[int, list] = defaultdict(list)
    by_track: dict[int, list] = defaultdict(list)

    if not traj_path.exists():
        return by_frame, by_track

    with open(traj_path, newline='') as fh:
        for row in csv.DictReader(fh):
            fidx     = int(row['frame_idx'])
            tid      = int(row['track_id'])
            cx       = float(row['cx'])
            cy       = float(row['cy'])
            occluded = row['occluded'].strip().lower() in ('1', 'true', 'yes')
            by_frame[fidx].append((tid, cx, cy, occluded))
            by_track[tid].append((fidx, cx, cy))

    for tid in by_track:
        by_track[tid].sort(key=lambda t: t[0])

    return by_frame, by_track


# ---------------------------------------------------------------------------
# Worm index loader
# ---------------------------------------------------------------------------

def _load_worms(data_dir: str) -> list[dict]:
    """Load worm_index.csv sorted by worm_id.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list[dict]
        One dict per worm with keys: worm_id, embryo_id, embryo_cx, embryo_cy,
        hatch_frame, primary_track_id, first_larval_frame, last_larval_frame.
    """
    p = path_worm_index(data_dir)
    if not p.exists():
        return []
    worms = []
    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            worms.append({
                'worm_id':            int(row['worm_id']),
                'embryo_id':          int(row['embryo_id']),
                'embryo_cx':          float(row['embryo_cx']),
                'embryo_cy':          float(row['embryo_cy']),
                'hatch_frame':        int(row['hatch_frame']),
                'primary_track_id':   int(row['primary_track_id']),
                'first_larval_frame': int(row['first_larval_frame']),
                'last_larval_frame':  int(row['last_larval_frame']),
            })
    worms.sort(key=lambda w: w['worm_id'])
    return worms


# ---------------------------------------------------------------------------
# Active worm filter
# ---------------------------------------------------------------------------

_EARLY_HATCH_FRAMES = 10   # worms present in the first N frames hatched before imaging

def _get_active_worm_indices(worms: list) -> list[int]:
    """Return indices of worms that need tracking.

    A worm is active if it either:
    - has a valid embryo position (embryo_id >= 0, embryo_cx/cy >= 0), or
    - first appears within the first ``_EARLY_HATCH_FRAMES`` frames (hatched before imaging).

    At most one worm per unique embryo_id is kept (first occurrence).

    Parameters
    ----------
    worms : list[dict]
        Full worm list sorted by worm_id.

    Returns
    -------
    list[int]
        Indices into *worms* for active worms, in original order.
    """
    seen: set[int] = set()
    active: list[int] = []
    for i, w in enumerate(worms):
        eid = w['embryo_id']
        has_embryo = eid >= 0 and w['embryo_cx'] >= 0 and w['embryo_cy'] >= 0
        early_hatch = 0 <= w['first_larval_frame'] < _EARLY_HATCH_FRAMES

        if has_embryo:
            if eid not in seen:
                seen.add(eid)
                active.append(i)
        elif early_hatch:
            active.append(i)
    return active


# ---------------------------------------------------------------------------
# Trajectory preview
# ---------------------------------------------------------------------------

def _show_worm_trajectory_plot(
    state: 'WormAssignState',
    img_shape: tuple[int, int],
) -> None:
    """Pop up a matplotlib window showing the assigned trajectory for the current worm.

    Each distinct track_id is drawn in a different color.

    Parameters
    ----------
    state : WormAssignState
        Viewer state (uses worm_idx and worm_tracks).
    img_shape : tuple of (H, W)
        Full-resolution image dimensions for axis limits.
    """
    w_idx = state.worm_idx
    worm  = state.worms[w_idx]
    wt    = state.worm_tracks[w_idx]          # (T, 3): [track_id, cx, cy]

    assigned = np.where(wt[:, 0] >= 0)[0]
    if len(assigned) == 0:
        print(f"W{worm['worm_id']}: no assigned frames to plot")
        return

    frames = assigned.tolist()
    tids   = [int(wt[f, 0]) for f in frames]
    xs     = [float(wt[f, 1]) for f in frames]
    ys     = [float(wt[f, 2]) for f in frames]

    unique_tids = sorted(set(tids))
    cmap_t      = plt.cm.get_cmap("tab10", max(len(unique_tids), 1))
    tid_color   = {t: cmap_t(i) for i, t in enumerate(unique_tids)}

    img_h, img_w = img_shape
    fig, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Worm {worm['worm_id']} trajectory  (embryo {worm['embryo_id']})", fontsize=11)

    sc = ax_xy.scatter(xs, ys, c=frames, cmap="plasma", s=6, zorder=2)
    for t in unique_tids:
        seg_pts = [(xs[i], ys[i]) for i in range(len(tids)) if tids[i] == t]
        if len(seg_pts) >= 2:
            sx, sy = zip(*seg_pts)
            ax_xy.plot(sx, sy, lw=0.5, color="gray", zorder=1)
    ax_xy.set_xlim(0, img_w)
    ax_xy.set_ylim(img_h, 0)
    ax_xy.set_xlabel("x (px)")
    ax_xy.set_ylabel("y (px)")
    ax_xy.set_title("Spatial path (colour = time)")
    plt.colorbar(sc, ax=ax_xy, label="frame")

    for t in unique_tids:
        mask = [i for i, tid in enumerate(tids) if tid == t]
        ax_t.scatter([frames[i] for i in mask], [xs[i] for i in mask],
                     s=4, color=tid_color[t], label=f"tid {t}", zorder=2)
    ax_t.set_xlabel("frame")
    ax_t.set_ylabel("x (px)")
    ax_t.set_title("x-position vs frame (colour = track_id)")
    ax_t.legend(fontsize=7, markerscale=2)

    plt.tight_layout()
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    bgr = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
    cv2.imshow("Worm Trajectory", bgr)
    plt.close(fig)
    print(f"W{worm['worm_id']}: {len(frames)} assigned frames, "
          f"{len(unique_tids)} track(s): {unique_tids}")


# ---------------------------------------------------------------------------
# Array I/O
# ---------------------------------------------------------------------------

def _load_or_init_array(data_dir: str, worms: list) -> np.ndarray:
    """Load worm_tracks.npy, migrating by worm_id if the worm list changed.

    If the saved array matches the current (W, T, 3) shape exactly it is
    returned as-is.  If the worm count changed (e.g. after re-running
    aggregate_embryo_tracks), rows are copied into a fresh array by matching
    saved worm_ids to the current worm list so that no previously-assigned
    data is lost.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    worms : list[dict]
        Current worm list sorted by worm_id.

    Returns
    -------
    np.ndarray
        Shape (W, T, 3), float32.
    """
    W = len(worms)
    p     = path_worm_tracks_npy(data_dir)
    p_ids = path_worm_tracks_ids(data_dir)

    if not p.exists():
        return np.full((W, 0, 3), -1.0, dtype=np.float32)  # T resolved in main

    arr = np.load(p)
    T   = arr.shape[1]
    new = np.full((W, T, 3), -1.0, dtype=np.float32)

    if arr.shape == (W, T, 3) and not p_ids.exists():
        # Exact match and no ids file — legacy load, assume order is correct.
        print(f"  Loaded worm_tracks.npy  shape={arr.shape}")
        return arr

    # Load the saved worm_id → row mapping.
    if p_ids.exists():
        old_ids = np.load(p_ids).tolist()   # list of worm_ids, one per old row
        old_id_to_row = {wid: r for r, wid in enumerate(old_ids)}
        n_migrated = 0
        for w_idx, worm in enumerate(worms):
            old_row = old_id_to_row.get(worm['worm_id'])
            if old_row is not None and old_row < arr.shape[0]:
                new[w_idx] = arr[old_row]
                n_migrated += 1
        if arr.shape[0] != W:
            print(f"  Migrated worm_tracks.npy ({arr.shape[0]}→{W} worms, "
                  f"{n_migrated} rows recovered)")
        else:
            print(f"  Loaded worm_tracks.npy  shape={arr.shape}")
        return new

    # No ids file — try recovering from the companion CSV (worm_id is explicit there).
    csv_path = path_worm_tracks_assigned_csv(data_dir)
    if csv_path.exists():
        worm_id_to_idx = {w['worm_id']: i for i, w in enumerate(worms)}
        n_recovered = 0
        with open(csv_path, newline='') as fh:
            for row in csv.DictReader(fh):
                wid = int(row['worm_id'])
                f   = int(row['frame_idx'])
                tid = int(row['track_id'])
                cx  = float(row['cx'])
                cy  = float(row['cy'])
                w_idx = worm_id_to_idx.get(wid)
                if w_idx is not None and f < T:
                    new[w_idx, f] = [tid, cx, cy]
                    n_recovered += 1
        print(f"  Recovered {n_recovered} assigned frames from worm_tracks_assigned.csv "
              f"(shape mismatch: {arr.shape[0]}→{W} worms)")
        return new

    print(f"  WARNING: worm_tracks.npy shape {arr.shape} != ({W},{T},3) "
          f"and no ids/CSV fallback found; reinitializing")
    return new


def _save_array(state: WormAssignState, data_dir: str) -> None:
    """Save worm_tracks.npy and companion CSV.

    Parameters
    ----------
    state : WormAssignState
        Current viewer state.
    data_dir : str
        Root data directory.
    """
    npy_path = path_worm_tracks_npy(data_dir)
    np.save(npy_path, state.worm_tracks)
    ids_path = path_worm_tracks_ids(data_dir)
    np.save(ids_path, np.array([w['worm_id'] for w in state.worms], dtype=np.int32))

    csv_path = path_worm_tracks_assigned_csv(data_dir)
    W, T, _ = state.worm_tracks.shape
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['worm_id', 'frame_idx', 'track_id', 'cx', 'cy'])
        for w_idx, worm in enumerate(state.worms):
            wid = worm['worm_id']
            for f in range(T):
                tid = state.worm_tracks[w_idx, f, 0]
                if tid >= 0:
                    cx = state.worm_tracks[w_idx, f, 1]
                    cy = state.worm_tracks[w_idx, f, 2]
                    writer.writerow([wid, f, int(tid), round(float(cx), 2), round(float(cy), 2)])

    # Persist deleted worm ids alongside the track array.
    _save_deleted_worms(data_dir, state)

    state.dirty = False
    total = int((state.worm_tracks[:, :, 0] >= 0).sum())
    print(f"Saved worm_tracks.npy + CSV  ({total} assigned frames, "
          f"{len(state.deleted_worm_indices)} worms deleted)")


# ---------------------------------------------------------------------------
# Deleted-worm I/O
# ---------------------------------------------------------------------------

def _load_deleted_worm_ids(data_dir: str) -> set[int]:
    """Load the set of deleted worm_ids from deleted_worms.json.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    set[int]
        worm_id values that have been marked as deleted.
    """
    p = path_deleted_worms(data_dir)
    if not p.exists():
        return set()
    try:
        with open(p) as fh:
            return set(json.load(fh).get('deleted_worm_ids', []))
    except (json.JSONDecodeError, KeyError):
        return set()


def _save_deleted_worms(data_dir: str, state: 'WormAssignState') -> None:
    """Persist deleted worm_ids to deleted_worms.json.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    state : WormAssignState
        Viewer state (reads deleted_worm_indices and worms list).
    """
    worm_ids = [state.worms[wi]['worm_id'] for wi in state.deleted_worm_indices]
    p = path_deleted_worms(data_dir)
    with open(p, 'w') as fh:
        json.dump({'deleted_worm_ids': sorted(worm_ids)}, fh, indent=2)


# ---------------------------------------------------------------------------
# Fill helpers
# ---------------------------------------------------------------------------

def _fill_forward(
    state: WormAssignState,
    frame_idx: int,
    by_frame: dict,
) -> int:
    """Propagate the current assignment forward through consecutive frames.

    Parameters
    ----------
    state : WormAssignState
        Viewer state (modified in-place).
    frame_idx : int
        Anchor frame.
    by_frame : dict
        frame_idx → list of (track_id, cx, cy, occluded).

    Returns
    -------
    int
        Number of new frames filled.
    """
    w_idx = state.worm_idx
    T = state.worm_tracks.shape[1]
    track_id = state.worm_tracks[w_idx, frame_idx, 0]
    if track_id < 0:
        return 0

    tid = int(track_id)
    batch = []
    for f in range(frame_idx + 1, T):
        pos = next(((cx, cy) for (t, cx, cy, _) in by_frame.get(f, []) if t == tid), None)
        if pos is None:
            break
        if state.worm_tracks[w_idx, f, 0] >= 0:
            break
        batch.append((w_idx, f, state.worm_tracks[w_idx, f].copy()))
        state.worm_tracks[w_idx, f] = [tid, pos[0], pos[1]]

    if batch:
        state.undo_stack.append(batch)
        state.dirty = True

    return len(batch)


def _fill_backward(
    state: WormAssignState,
    frame_idx: int,
    by_frame: dict,
) -> int:
    """Propagate the current assignment backward through consecutive frames.

    Parameters
    ----------
    state : WormAssignState
        Viewer state (modified in-place).
    frame_idx : int
        Anchor frame.
    by_frame : dict
        frame_idx → list of (track_id, cx, cy, occluded).

    Returns
    -------
    int
        Number of new frames filled.
    """
    w_idx = state.worm_idx
    track_id = state.worm_tracks[w_idx, frame_idx, 0]
    if track_id < 0:
        return 0

    tid = int(track_id)
    batch = []
    for f in range(frame_idx - 1, -1, -1):
        pos = next(((cx, cy) for (t, cx, cy, _) in by_frame.get(f, []) if t == tid), None)
        if pos is None:
            break
        if state.worm_tracks[w_idx, f, 0] >= 0:
            break
        batch.append((w_idx, f, state.worm_tracks[w_idx, f].copy()))
        state.worm_tracks[w_idx, f] = [tid, pos[0], pos[1]]

    if batch:
        state.undo_stack.append(batch)
        state.dirty = True

    return len(batch)


def _fill_forward_overwrite(
    state: WormAssignState,
    frame_idx: int,
    by_frame: dict,
) -> tuple[int, int]:
    """Propagate the current assignment forward, overwriting existing assignments.

    All frames from frame_idx+1 where the new track exists in by_frame are
    assigned to the new track.  Any frames beyond that which are still
    assigned to *any* track are cleared — this prevents stale assignments from
    an old track from reappearing after the switch point.

    Parameters
    ----------
    state : WormAssignState
        Viewer state (modified in-place).
    frame_idx : int
        Anchor frame (must already be assigned to the desired track).
    by_frame : dict
        frame_idx → list of (track_id, cx, cy, occluded).

    Returns
    -------
    tuple of (n_filled, n_cleared)
        n_filled: frames written with the new track.
        n_cleared: frames cleared beyond the new track's extent.
    """
    w_idx = state.worm_idx
    T = state.worm_tracks.shape[1]
    track_id = state.worm_tracks[w_idx, frame_idx, 0]
    if track_id < 0:
        return 0, 0

    tid = int(track_id)
    batch: list = []
    cutoff = T  # first frame where the new track was absent

    for f in range(frame_idx + 1, T):
        pos = next(((cx, cy) for (t, cx, cy, _) in by_frame.get(f, []) if t == tid), None)
        if pos is None:
            cutoff = f
            break
        batch.append((w_idx, f, state.worm_tracks[w_idx, f].copy()))
        state.worm_tracks[w_idx, f] = [tid, pos[0], pos[1]]

    # Clear stale assignments beyond the new track's extent so the old track
    # does not silently persist and appear to "revert."
    n_cleared = 0
    for f in range(cutoff, T):
        if state.worm_tracks[w_idx, f, 0] >= 0:
            batch.append((w_idx, f, state.worm_tracks[w_idx, f].copy()))
            state.worm_tracks[w_idx, f] = -1.0
            n_cleared += 1

    if batch:
        state.undo_stack.append(batch)
        state.dirty = True

    return len(batch) - n_cleared, n_cleared


# ---------------------------------------------------------------------------
# Mouse callback
# ---------------------------------------------------------------------------

def _make_mouse_cb(
    state: WormAssignState,
    by_frame: dict,
    scale: float,
    info_panel_h: int,
    frame_ref: dict,
) -> callable:
    """Return a mouse callback for track assignment.

    Parameters
    ----------
    state : WormAssignState
        Shared viewer state.
    by_frame : dict
        Per-frame track lookup.
    scale : float
        Display-to-full-res scale factor.
    info_panel_h : int
        Height of info panel (y offset for click coords).
    frame_ref : dict
        Mutable container with key 'frame_idx'.

    Returns
    -------
    callable
        OpenCV mouse callback.
    """
    def _cb(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return

        frame_idx = frame_ref['frame_idx']
        w_idx = state.worm_idx
        T = state.worm_tracks.shape[1]
        if not (0 <= frame_idx < T):
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            old_val = state.worm_tracks[w_idx, frame_idx].copy()
            state.worm_tracks[w_idx, frame_idx] = -1.0
            state.undo_stack.append([(w_idx, frame_idx, old_val)])
            state.dirty = True
            state.needs_redraw = True
            return

        # Convert display coords to image coords
        img_x = x / scale
        img_y = (y - info_panel_h) / scale

        entries = by_frame.get(frame_idx, [])
        if not entries:
            return

        best_tid, best_cx, best_cy, best_dist = None, 0.0, 0.0, float('inf')
        for tid, cx, cy, _ in entries:
            d = ((cx - img_x) ** 2 + (cy - img_y) ** 2) ** 0.5
            if d < best_dist:
                best_dist = d
                best_tid  = tid
                best_cx   = cx
                best_cy   = cy

        snap_radius = _SNAP_RADIUS_PX / scale
        if best_dist > snap_radius:
            return

        old_val = state.worm_tracks[w_idx, frame_idx].copy()
        state.worm_tracks[w_idx, frame_idx] = [best_tid, best_cx, best_cy]
        state.undo_stack.append([(w_idx, frame_idx, old_val)])
        state.dirty = True
        state.needs_redraw = True

    return _cb


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _draw_tracks(
    bgr: np.ndarray,
    frame_idx: int,
    by_frame: dict,
    by_track: dict,
    scale: float,
    state: WormAssignState,
) -> np.ndarray:
    """Draw all tracks with the current worm's assignment highlighted.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image (already scaled).
    frame_idx : int
        Current frame.
    by_frame : dict
        Per-frame track lookup.
    by_track : dict
        Per-track point list.
    scale : float
        Coordinate conversion factor.
    state : WormAssignState
        Viewer state.

    Returns
    -------
    np.ndarray
        BGR image with overlays.
    """
    out = bgr.copy()
    current = by_frame.get(frame_idx, [])
    w_idx = state.worm_idx
    T = state.worm_tracks.shape[1]

    # Build set of track_ids assigned to current worm at this frame
    assigned_tid = int(state.worm_tracks[w_idx, frame_idx, 0])

    # Build set of track_ids assigned to OTHER worms at this frame (for show_all)
    other_tids: dict[int, int] = {}  # track_id → worm_id
    if state.show_all_worms:
        for wi, worm in enumerate(state.worms):
            if wi == w_idx:
                continue
            t = int(state.worm_tracks[wi, frame_idx, 0])
            if t >= 0:
                other_tids[t] = worm['worm_id']

    for tid, cx, cy, occluded in current:
        color = _TRACK_COLORS[tid % len(_TRACK_COLORS)]

        # Draw trail
        trail = [(int(px * scale), int(py * scale))
                 for f, px, py in by_track[tid]
                 if frame_idx - _TRAIL_LEN <= f <= frame_idx]
        if len(trail) >= 2:
            pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
            thickness = 2 if tid == assigned_tid else 1
            cv2.polylines(out, [pts], isClosed=False, color=color,
                          thickness=thickness, lineType=cv2.LINE_AA)

        cx_d, cy_d = int(cx * scale), int(cy * scale)
        if occluded:
            cv2.circle(out, (cx_d, cy_d), 5, color, 1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(out, (cx_d, cy_d), 5, color, -1, lineType=cv2.LINE_AA)
        cv2.putText(out, str(tid), (cx_d + 7, cy_d - 4),
                    FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)

        # Magenta ring for current worm's assignment
        if tid == assigned_tid:
            cv2.circle(out, (cx_d, cy_d), 12, _COLOR_ASSIGNED_RING, 2, lineType=cv2.LINE_AA)

        # Green ring for other worms' assignments
        if tid in other_tids:
            wid = other_tids[tid]
            cv2.circle(out, (cx_d, cy_d), 9, _COLOR_OTHER_WORM, 1, lineType=cv2.LINE_AA)
            cv2.putText(out, f"W{wid}", (cx_d + 7, cy_d + 12),
                        FONT, FONT_SCALE, _COLOR_OTHER_WORM, FONT_THICKNESS, cv2.LINE_AA)

    return out


def _draw_embryo_marker(
    bgr: np.ndarray,
    worm: dict,
    frame_idx: int,
    state: WormAssignState,
    scale: float,
) -> np.ndarray:
    """Draw embryo position marker for current worm (cyan=assigned, red=unassigned).

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image.
    worm : dict
        Current worm record.
    frame_idx : int
        Current frame.
    state : WormAssignState
        Viewer state.
    scale : float
        Coordinate conversion factor.

    Returns
    -------
    np.ndarray
        BGR image with embryo marker.
    """
    ecx = worm['embryo_cx']
    ecy = worm['embryo_cy']
    if ecx < 0 or ecy < 0:
        return bgr

    out = bgr.copy()
    cx_d = int(ecx * scale)
    cy_d = int(ecy * scale)
    arm  = 10

    assigned = state.worm_tracks[state.worm_idx, frame_idx, 0] >= 0
    color = _COLOR_EMBRYO_OK if assigned else _COLOR_EMBRYO_MISS

    cv2.line(out, (cx_d - arm, cy_d), (cx_d + arm, cy_d), color, 1, lineType=cv2.LINE_AA)
    cv2.line(out, (cx_d, cy_d - arm), (cx_d, cy_d + arm), color, 1, lineType=cv2.LINE_AA)
    cv2.putText(out, f"E{worm['embryo_id']}", (cx_d + arm + 2, cy_d - 4),
                FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)
    return out


def _coverage_stats(state: WormAssignState) -> tuple[int, int]:
    """Return (n_assigned, n_span) for the current worm.

    Parameters
    ----------
    state : WormAssignState
        Viewer state.

    Returns
    -------
    tuple of (n_assigned, n_span)
        n_assigned: frames with track_id >= 0
        n_span: frames between first_larval_frame and last_larval_frame (inclusive)
    """
    w_idx = state.worm_idx
    worm  = state.worms[w_idx]
    fla   = worm['first_larval_frame']
    lla   = worm['last_larval_frame']

    n_assigned = int((state.worm_tracks[w_idx, :, 0] >= 0).sum())
    if fla >= 0 and lla >= 0:
        n_span = max(0, lla - fla + 1)
    else:
        n_span = 0

    return n_assigned, n_span


def _make_info_panel(
    width: int,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    n_dets: Optional[int],
    show_tracks: bool,
    n_tracks: Optional[int],
    state: WormAssignState,
) -> np.ndarray:
    """Build the top status panel.

    Parameters
    ----------
    width : int
        Panel width in pixels.
    frame_idx : int
        Current frame.
    n_frames : int
        Total frames.
    img_shape : tuple of (H, W)
        Original image dimensions.
    show_rois : bool
        ROI overlay active.
    n_dets : int or None
        Detection count.
    show_tracks : bool
        Track overlay active.
    n_tracks : int or None
        Active track count.
    state : WormAssignState
        Viewer state.

    Returns
    -------
    np.ndarray
        BGR info panel.
    """
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    h, w  = img_shape
    W_total = len(state.worms)
    w_idx   = state.worm_idx
    worm    = state.worms[w_idx]
    wid     = worm['worm_id']
    eid     = worm['embryo_id']
    hatch   = worm['hatch_frame']

    line1 = (f"Frame: {frame_idx}/{n_frames - 1}  |  Image: {w}x{h}  |  "
             f"Worm: {w_idx + 1}/{W_total} (W{wid}, E{eid}, hatch={hatch})")

    roi_tag = f"ROIs: {'ON' if show_rois else 'OFF'}"
    if n_dets is not None:
        roi_tag += f" ({n_dets})"
    trk_tag = f"Tracks: {'ON' if show_tracks else 'OFF'}"
    if n_tracks is not None:
        trk_tag += f" ({n_tracks})"
    n_asgn, n_span = _coverage_stats(state)
    asgn_tag = f"Assigned: {n_asgn}/{n_span}"
    all_tag  = f"AllWorms: {'ON' if state.show_all_worms else 'OFF'}"
    line2 = f"{roi_tag}  |  {trk_tag}  |  {asgn_tag}  |  {all_tag}"

    cur_tid = int(state.worm_tracks[w_idx, frame_idx, 0])
    tid_str = str(cur_tid) if cur_tid >= 0 else "none"
    dirty_str = "YES" if state.dirty else "no"
    line3 = f"Current assignment: track {tid_str}  |  Dirty: {dirty_str}"

    cv2.putText(panel, line1, (8, 14), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line2, (8, 30), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line3, (8, 46), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    return panel


def _make_side_panel(height: int, state: WormAssignState) -> np.ndarray:
    """Build the right-side worm context panel.

    Parameters
    ----------
    height : int
        Panel height.
    state : WormAssignState
        Viewer state.

    Returns
    -------
    np.ndarray
        BGR side panel.
    """
    panel = np.full((height, _SIDE_PANEL_W, 3), (25, 25, 25), dtype=np.uint8)
    w_idx = state.worm_idx
    worm  = state.worms[w_idx]
    W     = len(state.worms)

    cv2.putText(panel, f"Worm {worm['worm_id']} / {W}", (8, 18),
                FONT, FONT_SCALE, COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    cv2.line(panel, (4, 22), (_SIDE_PANEL_W - 4, 22), (80, 80, 80), 1)

    y = 38
    lines = [
        f"Embryo:  {worm['embryo_id']}",
        f"Hatch:   {worm['hatch_frame']}",
        f"Larval:  {worm['first_larval_frame']} - {worm['last_larval_frame']}",
        f"PTrack:  {worm['primary_track_id']}",
    ]
    for line in lines:
        if y + 14 > height:
            break
        cv2.putText(panel, line, (8, y), FONT, FONT_SCALE, COLOR_TEXT,
                    FONT_THICKNESS, cv2.LINE_AA)
        y += 16

    y += 4
    cv2.line(panel, (4, y), (_SIDE_PANEL_W - 4, y), (80, 80, 80), 1)
    y += 14

    n_asgn, n_span = _coverage_stats(state)
    gaps = max(0, n_span - n_asgn)
    cv2.putText(panel, f"Assigned: {n_asgn}", (8, y), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    y += 16
    cv2.putText(panel, f"Gaps:     {gaps}", (8, y), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    y += 24

    active   = state.active_worm_indices
    n_del    = len(state.deleted_worm_indices)
    n_periph = len(state.worms) - len(active) - n_del
    cv2.line(panel, (4, y - 8), (_SIDE_PANEL_W - 4, y - 8), (80, 80, 80), 1)
    header = f"Active({len(active)}) periph:{n_periph} del:{n_del}"
    cv2.putText(panel, header, (8, y), FONT, FONT_SCALE,
                (180, 180, 180), FONT_THICKNESS, cv2.LINE_AA)
    y += 16

    for wi in active:
        w = state.worms[wi]
        if y + 10 > height:
            cv2.putText(panel, "...", (8, y), FONT, FONT_SCALE,
                        COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
            break
        n = int((state.worm_tracks[wi, :, 0] >= 0).sum())
        fla = w['first_larval_frame']
        lla = w['last_larval_frame']
        span = max(0, lla - fla + 1) if fla >= 0 and lla >= 0 else 0
        marker = ">" if wi == w_idx else " "
        color  = (200, 200, 255) if wi == w_idx else COLOR_TEXT
        label  = f"{marker}W{w['worm_id']}: {n}/{span}"
        cv2.putText(panel, label, (8, y), FONT, FONT_SCALE, color,
                    FONT_THICKNESS, cv2.LINE_AA)
        y += 14

    return panel


def _make_keymap_panel(width: int) -> np.ndarray:
    """Build the bottom keymap hint panel.

    Parameters
    ----------
    width : int
        Panel width.

    Returns
    -------
    np.ndarray
        BGR keymap panel.
    """
    panel = np.full((KEYMAP_HEIGHT, width, 3), COLOR_KEYMAP_BG, dtype=np.uint8)
    cv2.putText(panel, KEYMAP_LABEL, (8, 20), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    return panel


def _render(
    frame: np.ndarray,
    scale: float,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    boxes: Optional[np.ndarray],
    masks: Optional[np.ndarray],
    labels: Optional[np.ndarray],
    show_tracks: bool,
    by_frame: dict,
    by_track: dict,
    state: WormAssignState,
) -> np.ndarray:
    """Compose the full display canvas.

    Parameters
    ----------
    frame : np.ndarray
        Raw grayscale frame.
    scale : float
        Display scale factor.
    frame_idx : int
        Current frame index.
    n_frames : int
        Total frame count.
    img_shape : tuple of (H, W)
        Original image dimensions.
    show_rois : bool
        Whether to draw detection overlays.
    boxes, masks, labels : arrays or None
        Detection data.
    show_tracks : bool
        Whether to draw track trails.
    by_frame, by_track : dicts
        Trajectory lookups.
    state : WormAssignState
        Viewer state.

    Returns
    -------
    np.ndarray
        Composed BGR canvas.
    """
    gray       = _normalize_frame(frame)
    bgr_full   = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    bh, bw     = bgr_full.shape[:2]
    interp     = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    bgr_scaled = cv2.resize(bgr_full, (int(bw * scale), int(bh * scale)),
                            interpolation=interp)

    if show_rois and boxes is not None and len(boxes) > 0:
        img_panel = _draw_detections(bgr_scaled, boxes, masks, labels, scale)
    else:
        img_panel = bgr_scaled

    if show_tracks:
        img_panel = _draw_tracks(img_panel, frame_idx, by_frame, by_track, scale, state)

    if state.show_embryo:
        worm = state.worms[state.worm_idx]
        img_panel = _draw_embryo_marker(img_panel, worm, frame_idx, state, scale)

    disp_w   = img_panel.shape[1]
    n_dets   = len(boxes) if boxes is not None else None
    n_tracks = len(by_frame.get(frame_idx, []))

    info_panel   = _make_info_panel(disp_w + _SIDE_PANEL_W,
                                    frame_idx, n_frames, img_shape,
                                    show_rois, n_dets, show_tracks, n_tracks, state)
    keymap_panel = _make_keymap_panel(disp_w + _SIDE_PANEL_W)
    side_panel   = _make_side_panel(img_panel.shape[0], state)

    body = np.concatenate([img_panel, side_panel], axis=1)
    return np.concatenate([info_panel, body, keymap_panel], axis=0)


# ---------------------------------------------------------------------------
# Undo helper
# ---------------------------------------------------------------------------

def _apply_undo_batch(state: WormAssignState, batch: list) -> int:
    """Apply one undo batch, handling both frame changes and worm deletions.

    A deletion batch starts with a ``('DELETE', w_idx, was_active)`` sentinel
    followed by ordinary ``(w_idx, f, old_val)`` frame entries.

    Parameters
    ----------
    state : WormAssignState
        Viewer state (modified in-place).
    batch : list
        Undo entry popped from ``state.undo_stack``.

    Returns
    -------
    int
        Number of frame entries restored.
    """
    if not isinstance(batch, list):
        batch = [batch]

    # Check for delete sentinel at position 0.
    is_delete = (
        batch
        and isinstance(batch[0], tuple)
        and len(batch[0]) == 3
        and batch[0][0] == 'DELETE'
    )

    frame_entries = batch[1:] if is_delete else batch
    for wi, f, old_val in frame_entries:
        state.worm_tracks[wi, f] = old_val

    if is_delete:
        _, wi, was_active = batch[0]
        state.deleted_worm_indices.discard(wi)
        if was_active and wi not in state.active_worm_indices:
            state.active_worm_indices = sorted(state.active_worm_indices + [wi])

    return len(frame_entries)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the worm-centered assignment viewer."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-d', '--data-dir', dest='data_dir', required=True,
                        help='Root data directory')
    parser.add_argument('--display-max', dest='display_max', type=int,
                        default=DISPLAY_MAX,
                        help=f'Maximum display dimension (default: {DISPLAY_MAX})')
    parser.add_argument('--zoom', dest='zoom', type=float, default=1.0,
                        help='Display zoom factor (default: 1.0)')
    parser.add_argument('--start-worm', dest='start_worm', type=int, default=1,
                        help='1-based worm_id to start at (default: 1)')
    args = parser.parse_args()
    data_dir = args.data_dir

    print(f"Opening NDTiffGrid from {data_dir} ...")
    try:
        raw_grid = NDTiffGrid(path_bf_pointer(data_dir))
    except Exception as exc:
        print(f"Error opening image data: {exc}", file=sys.stderr)
        sys.exit(1)

    reader    = FrameReader(raw_grid)
    n_frames  = reader.n_frames
    img_shape = reader.img_shape
    img_h, img_w = img_shape
    print(f"  n_frames={n_frames}  shape={img_shape}")

    base_scale = min(args.display_max / img_h, args.display_max / img_w)
    scale      = base_scale * args.zoom

    print("  Loading trajectories ...")
    by_frame, by_track = _load_trajectories(data_dir)
    if not by_track:
        print("  No trajectories found — run the tracker first")

    print("  Loading worm index ...")
    worms = _load_worms(data_dir)
    if not worms:
        print("  No worm_index.csv found — run aggregate_embryo_tracks first")
        sys.exit(1)
    W = len(worms)
    print(f"  {W} worms loaded")

    print("  Loading or initializing worm_tracks.npy ...")
    worm_tracks = _load_or_init_array(data_dir, worms)
    # If the saved array had fewer frames than the current acquisition, expand it.
    T = n_frames
    if worm_tracks.shape[1] != T:
        expanded = np.full((W, T, 3), -1.0, dtype=np.float32)
        copy_T = min(worm_tracks.shape[1], T)
        expanded[:, :copy_T, :] = worm_tracks[:, :copy_T, :]
        worm_tracks = expanded

    # Determine starting worm index
    start_worm_idx = 0
    for i, w in enumerate(worms):
        if w['worm_id'] == args.start_worm:
            start_worm_idx = i
            break

    active_worm_indices = _get_active_worm_indices(worms)
    if not active_worm_indices:
        print("  WARNING: no worms with valid embryo positions found; showing all worms")
        active_worm_indices = list(range(W))

    print("  Loading deleted worms ...")
    deleted_worm_ids = _load_deleted_worm_ids(data_dir)
    deleted_worm_indices: set[int] = set()
    for i, w in enumerate(worms):
        if w['worm_id'] in deleted_worm_ids:
            deleted_worm_indices.add(i)
    active_worm_indices = [i for i in active_worm_indices if i not in deleted_worm_indices]
    if deleted_worm_ids:
        print(f"  {len(deleted_worm_ids)} deleted worm(s) loaded")

    print(f"  {len(active_worm_indices)} active worms, "
          f"{W - len(active_worm_indices) - len(deleted_worm_indices)} peripheral, "
          f"{len(deleted_worm_indices)} deleted")

    # Clamp start worm to an active index if possible.
    if start_worm_idx not in active_worm_indices and active_worm_indices:
        start_worm_idx = active_worm_indices[0]

    state = WormAssignState(
        worm_tracks=worm_tracks,
        worm_idx=start_worm_idx,
        worms=worms,
        active_worm_indices=active_worm_indices,
        deleted_worm_indices=deleted_worm_indices,
    )

    # Start at first_larval_frame of the starting worm
    frame_idx = max(0, worms[start_worm_idx]['first_larval_frame'])
    boxes, masks, labels = _load_detections(frame_idx, data_dir)

    frame_ref = {'frame_idx': frame_idx}

    cv2.namedWindow("assign_worm_tracks", cv2.WINDOW_AUTOSIZE)
    cb = _make_mouse_cb(state, by_frame, scale, INFO_PANEL_HEIGHT, frame_ref)
    cv2.setMouseCallback("assign_worm_tracks", cb, frame_ref)

    shift_held = False

    while True:
        canvas = _render(
            reader.get_frame(frame_idx), scale, frame_idx, n_frames,
            img_shape, state.show_rois, boxes, masks, labels,
            state.show_tracks, by_frame, by_track, state,
        )
        cv2.imshow("assign_worm_tracks", canvas)
        state.needs_redraw = False

        raw_key = cv2.waitKey(30)
        if raw_key == -1:
            continue
        key = raw_key & 0xFF

        if raw_key in (225, 226):   # Shift keys
            shift_held = True
            continue
        if shift_held and ord('a') <= key <= ord('z'):
            key -= 32
        shift_held = False
        frame_ref['frame_idx'] = frame_idx

        if key in (KEY_QUIT, 27):
            if state.dirty:
                _save_array(state, data_dir)
                print("Auto-saved on quit.")
            break

        elif key == KEY_SAVE:
            _save_array(state, data_dir)

        elif key == KEY_NEXT_FRAME:
            frame_idx = min(frame_idx + 1, n_frames - 1)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_PREV_FRAME:
            frame_idx = max(frame_idx - 1, 0)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key in (KEY_NEXT_100, KEY_NEXT_100_ALT):
            frame_idx = min(frame_idx + 100, n_frames - 1)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key in (KEY_PREV_100, KEY_PREV_100_ALT):
            frame_idx = max(frame_idx - 100, 0)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_NEXT_WORM:
            active = state.active_worm_indices
            try:
                pos = active.index(state.worm_idx)
            except ValueError:
                pos = -1
            state.worm_idx = active[min(pos + 1, len(active) - 1)]
            fla = worms[state.worm_idx]['first_larval_frame']
            if fla >= 0:
                frame_idx = max(0, min(fla, n_frames - 1))
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_PREV_WORM:
            active = state.active_worm_indices
            try:
                pos = active.index(state.worm_idx)
            except ValueError:
                pos = len(active)
            state.worm_idx = active[max(pos - 1, 0)]
            fla = worms[state.worm_idx]['first_larval_frame']
            if fla >= 0:
                frame_idx = max(0, min(fla, n_frames - 1))
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_FIRST_ASSIGNED:
            w_idx = state.worm_idx
            tids = np.where(state.worm_tracks[w_idx, :, 0] >= 0)[0]
            if len(tids) > 0:
                frame_idx = int(tids[0])
                boxes, masks, labels = _load_detections(frame_idx, data_dir)
            else:
                print(f"W{worms[w_idx]['worm_id']}: no assigned frames yet")

        elif key == KEY_LAST_ASSIGNED:
            w_idx = state.worm_idx
            tids = np.where(state.worm_tracks[w_idx, :, 0] >= 0)[0]
            if len(tids) > 0:
                frame_idx = int(tids[-1])
                boxes, masks, labels = _load_detections(frame_idx, data_dir)
            else:
                print(f"W{worms[w_idx]['worm_id']}: no assigned frames yet")

        elif key == KEY_FIRST_LARVAL:
            fla = worms[state.worm_idx]['first_larval_frame']
            if fla >= 0:
                frame_idx = max(0, min(fla, n_frames - 1))
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_LAST_LARVAL:
            lla = worms[state.worm_idx]['last_larval_frame']
            if lla >= 0:
                frame_idx = max(0, min(lla, n_frames - 1))
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_FILL_FORWARD:
            n = _fill_forward(state, frame_idx, by_frame)
            if n:
                print(f"Fill forward: {n} frames")

        elif key == KEY_FILL_BACKWARD:
            n = _fill_backward(state, frame_idx, by_frame)
            if n:
                print(f"Fill backward: {n} frames")

        elif key == KEY_FILL_FULL:
            nf = _fill_forward(state, frame_idx, by_frame)
            nb = _fill_backward(state, frame_idx, by_frame)
            if nf + nb:
                print(f"Full fill: {nf + nb} frames ({nf} fwd, {nb} bwd)")

        elif key == KEY_SWITCH_TRACK:
            n_filled, n_cleared = _fill_forward_overwrite(state, frame_idx, by_frame)
            if n_filled or n_cleared:
                tid = int(state.worm_tracks[state.worm_idx, frame_idx, 0])
                print(f"Switch track: {n_filled} frames filled with track {tid}, "
                      f"{n_cleared} stale frames cleared")
            else:
                print("Switch track: no frames updated (no current assignment or track ends here)")

        elif key == KEY_CLEAR_FRAME:
            w_idx = state.worm_idx
            old_val = state.worm_tracks[w_idx, frame_idx].copy()
            state.worm_tracks[w_idx, frame_idx] = -1.0
            state.undo_stack.append([(w_idx, frame_idx, old_val)])
            state.dirty = True

        elif key == KEY_CLEAR_WORM:
            w_idx = state.worm_idx
            wid   = worms[w_idx]['worm_id']
            n_cleared = int((state.worm_tracks[w_idx, :, 0] >= 0).sum())
            state.worm_tracks[w_idx, :] = -1.0
            state.dirty = True
            print(f"Cleared {n_cleared} frames for W{wid}")

        elif key == KEY_CLEAR_FORWARD:
            w_idx = state.worm_idx
            wid   = worms[w_idx]['worm_id']
            T     = state.worm_tracks.shape[1]
            n_cleared = int((state.worm_tracks[w_idx, frame_idx:, 0] >= 0).sum())
            batch = [(w_idx, f, state.worm_tracks[w_idx, f].copy())
                     for f in range(frame_idx, T)
                     if state.worm_tracks[w_idx, f, 0] >= 0]
            state.worm_tracks[w_idx, frame_idx:] = -1.0
            if batch:
                state.undo_stack.append(batch)
                state.dirty = True
            print(f"Cleared {n_cleared} frames forward from {frame_idx} for W{wid}")

        elif key == KEY_UNDO_CLICK:
            if state.undo_stack:
                n = _apply_undo_batch(state, state.undo_stack.pop())
                state.dirty = True
                print(f"Undid {n} frame(s)")

        elif key == KEY_UNDO_FILL:
            if state.undo_stack:
                n = _apply_undo_batch(state, state.undo_stack.pop())
                state.dirty = True
                print(f"Undid batch ({n} frames)")

        elif key == KEY_DELETE_WORM:
            w_idx = state.worm_idx
            wid   = worms[w_idx]['worm_id']
            was_active = w_idx in state.active_worm_indices
            T = state.worm_tracks.shape[1]
            # Save all currently-assigned frames for undo.
            frame_entries = [
                (w_idx, f, state.worm_tracks[w_idx, f].copy())
                for f in range(T)
                if state.worm_tracks[w_idx, f, 0] >= 0
            ]
            batch = [('DELETE', w_idx, was_active)] + frame_entries
            state.worm_tracks[w_idx, :] = -1.0
            state.deleted_worm_indices.add(w_idx)
            state.active_worm_indices = [i for i in state.active_worm_indices if i != w_idx]
            state.undo_stack.append(batch)
            state.dirty = True
            # Navigate to the next available active worm.
            if state.active_worm_indices:
                next_wi = next((i for i in state.active_worm_indices if i > w_idx),
                               state.active_worm_indices[-1])
                state.worm_idx = next_wi
                fla = worms[state.worm_idx]['first_larval_frame']
                if fla >= 0:
                    frame_idx = max(0, min(fla, n_frames - 1))
                    boxes, masks, labels = _load_detections(frame_idx, data_dir)
            print(f"Deleted W{wid} ({len(frame_entries)} frames cleared). "
                  f"{len(state.active_worm_indices)} active worms remain. Press u to undo.")

        elif key == KEY_VIEW_TRAJ:
            _show_worm_trajectory_plot(state, img_shape)

        elif key == KEY_TOGGLE_ROIS:
            state.show_rois = not state.show_rois

        elif key == KEY_TOGGLE_TRACKS:
            state.show_tracks = not state.show_tracks

        elif key == KEY_TOGGLE_EMBRYO:
            state.show_embryo = not state.show_embryo

        elif key == KEY_TOGGLE_ALL:
            state.show_all_worms = not state.show_all_worms

        frame_ref['frame_idx'] = frame_idx

    reader.close()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
