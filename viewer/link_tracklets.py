#!/usr/bin/env python3
"""
Keyboard- and mouse-driven OpenCV viewer for manually linking broken tracklets.

After running the tracker, a single worm may be split into multiple tracklets
due to occlusion or missed detections.  This tool lets the user designate that
two tracklets belong to the same worm by clicking to select and then link them.
Corrections are recorded in ``processing/tracklet_links.json`` and applied to
the ``*_linked.csv`` working copies by ``scripts/apply_tracklet_links.py``.

The viewer reads from ``trajectories_linked.csv`` only; the original tracker
outputs (``trajectories.csv`` etc.) are never touched.

Usage
-----
    python viewer/link_tracklets.py -d <data_dir> [--display-max 1800] [--zoom 1.0]

Keybindings
-----------
    j / k   prev / next frame
    [ / ]   jump to first / last frame of the selected track
    r       toggle ROI overlay
    t       toggle track overlay
    l       toggle LINK mode  (click assigns second track to link to selection)
    c       clear current selection
    u       undo last link
    s       save links to processing/tracklet_links.json
    q / Esc quit (auto-saves if unsaved changes exist)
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

from tracking import path_larval_rois, path_larval_masks, path_larval_labels, path_bf_pointer
from tracking.aux import (
    path_trajectories_linked,
    path_tracklet_links,
    path_tracklet_swaps,
    path_worm_index,
    path_worm_tracks,
)
from tracking.detection import decode_masks, tighten_boxes
from pipemanager.imgstruct import NDTiffGrid

# Import shared utilities from tracks.py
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
KEY_QUIT          = ord("q")
KEY_PREV_FRAME    = ord("j")
KEY_NEXT_FRAME    = ord("k")
KEY_PREV_100      = ord("J")
KEY_NEXT_100      = ord("K")
KEY_TRACK_START   = ord("[")
KEY_TRACK_END     = ord("]")
KEY_TOGGLE_ROIS   = ord("r")
KEY_TOGGLE_TRACKS = ord("t")
KEY_LINK_MODE     = ord("l")
KEY_SWAP_MODE     = ord("x")
KEY_CLEAR_SEL     = ord("c")
KEY_UNDO          = ord("u")
KEY_SAVE          = ord("s")
KEY_TOGGLE_EMBRYOS    = ord("e")
KEY_TOGGLE_WORMS      = ord("w")
KEY_PAIR_MODE         = ord("p")
KEY_VIEW_TRAJECTORY   = ord("v")

KEYMAP_LABEL = (
    "j/k: prev/next  J/K: -/+100  [/]: track start/end  r: ROIs  t: tracks  e: embryos  w: worms  "
    "l: link  x: swap  p: pair worm  v: view traj  c: clear sel  u: undo  s: save  q: quit"
)

# Pixel radius within which a click is snapped to the nearest track centroid.
_SNAP_RADIUS_PX = 20

# Side panel width (pixels) for the links list.
_SIDE_PANEL_W = 220

# Colors (BGR)
_COLOR_SELECTED   = (255, 255, 255)   # white ring for selected track
_COLOR_LINK_LINE  = (255, 220, 0)     # cyan-yellow dashed line between linked endpoints
_COLOR_LINK_MODE  = (0, 200, 255)     # info-panel highlight when link mode is active
_COLOR_SWAP_MODE  = (0, 140, 255)     # orange — info-panel highlight when swap mode is active
_COLOR_SWAP_RING  = (0, 140, 255)     # orange ring around tracks at their swap frame
_COLOR_EMBRYO     = (255, 255, 0)     # cyan cross + label for embryo positions
_COLOR_WORM       = (180, 255, 180)   # light green worm ID label
_COLOR_PAIR_MODE  = (255, 0, 200)     # magenta — info-panel highlight when pair mode is active
_COLOR_PAIR_FIRST = (255, 255, 255)   # white ring (larger) for the first pick in pair mode


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class LinkState:
    """Mutable viewer state shared between the main loop and mouse callback."""
    selected_id: Optional[int] = None
    links: list = field(default_factory=list)   # list of (from_id, to_id)
    swaps: list = field(default_factory=list)   # list of (frame_idx, track_a, track_b)
    dirty: bool = False
    link_mode: bool = False
    swap_mode: bool = False
    pair_mode: bool = False
    pair_first: Optional[tuple] = None          # (frame_idx, track_id, cx, cy)
    needs_redraw: bool = False


# ---------------------------------------------------------------------------
# Trajectory loader (reads *_linked.csv)
# ---------------------------------------------------------------------------

def _load_trajectories_linked(
    data_dir: str,
) -> tuple[dict, dict]:
    """Load trajectories_linked.csv and build per-frame and per-track lookups.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple of (by_frame, by_track)
        ``by_frame`` : dict mapping frame_idx → list of (track_id, cx, cy, occluded)
        ``by_track``  : dict mapping track_id → list of (frame_idx, cx, cy) sorted by frame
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


def _build_track_bounds(
    by_track: dict,
) -> dict[int, tuple[int, int]]:
    """Return mapping of track_id → (first_frame, last_frame).

    Parameters
    ----------
    by_track : dict
        Per-track list of (frame_idx, cx, cy) sorted by frame.

    Returns
    -------
    dict[int, tuple[int, int]]
        First and last frame index for each track.
    """
    return {tid: (pts[0][0], pts[-1][0]) for tid, pts in by_track.items()}


# ---------------------------------------------------------------------------
# Links I/O
# ---------------------------------------------------------------------------

def _load_links(data_dir: str) -> list[tuple[int, int]]:
    """Load existing tracklet_links.json if present.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list of (from_id, to_id)
    """
    p = path_tracklet_links(data_dir)
    if not p.exists():
        return []
    with open(p) as fh:
        payload = json.load(fh)
    return [(d['from_id'], d['to_id']) for d in payload.get('links', [])]


def _save_links(data_dir: str, links: list[tuple[int, int]]) -> None:
    """Write links to processing/tracklet_links.json.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    links : list of (from_id, to_id)
        Confirmed tracklet links.
    """
    p = path_tracklet_links(data_dir)
    payload = {'links': [{'from_id': a, 'to_id': b} for a, b in links]}
    with open(p, 'w') as fh:
        json.dump(payload, fh, indent=2)


def _load_swaps(data_dir: str) -> list[tuple[int, int, int]]:
    """Load existing tracklet_swaps.json if present.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list of (frame_idx, track_a, track_b)
    """
    p = path_tracklet_swaps(data_dir)
    if not p.exists():
        return []
    with open(p) as fh:
        payload = json.load(fh)
    return [(d['frame_idx'], d['track_a'], d['track_b']) for d in payload.get('swaps', [])]


def _save_swaps(data_dir: str, swaps: list[tuple[int, int, int]]) -> None:
    """Write swaps to processing/tracklet_swaps.json.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    swaps : list of (frame_idx, track_a, track_b)
        Confirmed track-swap events.
    """
    p = path_tracklet_swaps(data_dir)
    payload = {'swaps': [{'frame_idx': f, 'track_a': a, 'track_b': b} for f, a, b in swaps]}
    with open(p, 'w') as fh:
        json.dump(payload, fh, indent=2)


# ---------------------------------------------------------------------------
# Pair resolution
# ---------------------------------------------------------------------------

def _resolve_pair(
    state: LinkState,
    first: tuple,
    second: tuple,
    by_track: dict,
) -> None:
    """Determine and record the minimal link or swap to join two worm picks.

    Parameters
    ----------
    state : LinkState
        Viewer state where links/swaps are recorded.
    first : tuple of (frame_idx, track_id, cx, cy)
        First worm pick.
    second : tuple of (frame_idx, track_id, cx, cy)
        Second worm pick.
    by_track : dict
        Per-track trajectory lookup (track_id → sorted list of (frame_idx, cx, cy)).
    """
    f1, tid1, _, _ = first
    f2, tid2, _, _ = second

    # Ensure f1 <= f2.
    if f1 > f2:
        f1, tid1, f2, tid2 = f2, tid2, f1, tid1

    if tid1 == tid2:
        print(f"Pair: both clicks on track {tid1} — no action needed")
        return

    # Always create a link in click-order: the user is saying "these two detections
    # are the same worm at different timepoints."  Swap mode (x) exists for the
    # separate case of correcting tracker identity confusion between worms.
    state.links.append((tid1, tid2))
    state.dirty = True
    print(f"Pair → link tracks {tid1} → {tid2}")


# ---------------------------------------------------------------------------
# Mouse callback
# ---------------------------------------------------------------------------

def _make_mouse_cb(
    state: LinkState,
    by_frame: dict,
    scale: float,
    info_panel_h: int,
) -> callable:
    """Return a mouse callback that handles track selection and linking.

    Parameters
    ----------
    state : LinkState
        Shared viewer state.
    by_frame : dict
        Per-frame trajectory lookup.
    scale : float
        Display-to-full-res scale factor.
    info_panel_h : int
        Height of the info panel above the image (to offset y clicks).

    Returns
    -------
    callable
        OpenCV mouse callback.
    """
    def _cb(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Convert display coords to full-res image coords.
        # Also subtract the info panel offset on y.
        img_x = x / scale
        img_y = (y - info_panel_h) / scale

        # Find nearest track centroid in the *current* frame.
        # We store the current frame index via a mutable container.
        frame_idx: int = param['frame_idx']
        entries = by_frame.get(frame_idx, [])
        if not entries:
            return

        best_tid, best_dist = None, float('inf')
        for tid, cx, cy, _ in entries:
            d = ((cx - img_x) ** 2 + (cy - img_y) ** 2) ** 0.5
            if d < best_dist:
                best_dist = d
                best_tid  = tid

        snap_radius = _SNAP_RADIUS_PX / scale
        if best_dist > snap_radius:
            return  # click not close enough to any track

        # Pair mode: two clicks identify the same worm across frames.
        if state.pair_mode:
            best_cx = best_cy = 0.0
            for tid, cx, cy, _ in entries:
                if tid == best_tid:
                    best_cx, best_cy = cx, cy
                    break
            if state.pair_first is None:
                state.pair_first = (frame_idx, best_tid, best_cx, best_cy)
                state.selected_id = best_tid
                print(f"Pair: first pick — track {best_tid} at frame {frame_idx}")
            else:
                second = (frame_idx, best_tid, best_cx, best_cy)
                _resolve_pair(state, state.pair_first, second, param['by_track'])
                state.pair_first  = None
                state.selected_id = None
            state.needs_redraw = True
            return

        if state.selected_id is None:
            state.selected_id = best_tid
        elif state.link_mode and best_tid != state.selected_id:
            state.links.append((state.selected_id, best_tid))
            state.dirty = True
            state.selected_id = None
        elif state.swap_mode and best_tid != state.selected_id:
            state.swaps.append((frame_idx, state.selected_id, best_tid))
            state.dirty = True
            state.selected_id = None
        else:
            # Change selection (no active mode, or clicked same track).
            state.selected_id = best_tid

        state.needs_redraw = True

    return _cb


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _draw_tracks_with_links(
    bgr: np.ndarray,
    frame_idx: int,
    by_frame: dict,
    by_track: dict,
    scale: float,
    state: LinkState,
    trail_len: int = _TRAIL_LEN,
    worm_id_map: Optional[dict] = None,
    show_worms: bool = False,
) -> np.ndarray:
    """Draw track trails, selection ring, and link lines on *bgr*.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image (already scaled).
    frame_idx : int
        Current frame index.
    by_frame : dict
        Per-frame trajectory lookup.
    by_track : dict
        Per-track trajectory lookup.
    scale : float
        Coordinate conversion factor.
    state : LinkState
        Current viewer state (selected_id, links).
    trail_len : int
        Number of past frames to include in polyline trail.
    worm_id_map : dict or None
        Maps track_id → worm_id; drawn as a secondary label when show_worms is True.
    show_worms : bool
        Whether to draw worm ID labels.

    Returns
    -------
    np.ndarray
        BGR image with overlays drawn.
    """
    out = bgr.copy()
    current = by_frame.get(frame_idx, [])

    # Track IDs involved in a swap at exactly this frame (for orange ring).
    swap_ids_here: set[int] = set()
    for f, ta, tb in state.swaps:
        if f == frame_idx:
            swap_ids_here.add(ta)
            swap_ids_here.add(tb)

    for tid, cx, cy, occluded in current:
        color = _TRACK_COLORS[tid % len(_TRACK_COLORS)]

        trail = [(int(x * scale), int(y * scale))
                 for f, x, y in by_track[tid]
                 if frame_idx - trail_len <= f <= frame_idx]
        if len(trail) >= 2:
            pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], isClosed=False, color=color,
                          thickness=1, lineType=cv2.LINE_AA)

        cx_d, cy_d = int(cx * scale), int(cy * scale)
        if occluded:
            cv2.circle(out, (cx_d, cy_d), 5, color, 1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(out, (cx_d, cy_d), 5, color, -1, lineType=cv2.LINE_AA)
        cv2.putText(out, str(tid), (cx_d + 7, cy_d - 4),
                    FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)

        if show_worms and worm_id_map is not None:
            wid = worm_id_map.get(tid)
            if wid is not None:
                cv2.putText(out, f"W{wid}", (cx_d + 7, cy_d + 10),
                            FONT, FONT_SCALE, _COLOR_WORM, FONT_THICKNESS, cv2.LINE_AA)

        # Highlight selected track with a white ring (larger in pair mode first pick).
        if tid == state.selected_id:
            ring_r = 14 if (state.pair_mode and state.pair_first is not None
                            and state.pair_first[1] == tid) else 10
            cv2.circle(out, (cx_d, cy_d), ring_r, _COLOR_SELECTED, 2, lineType=cv2.LINE_AA)

        # Orange ring for tracks involved in a swap at this frame.
        if tid in swap_ids_here:
            cv2.circle(out, (cx_d, cy_d), 14, _COLOR_SWAP_RING, 2, lineType=cv2.LINE_AA)

    # Draw a dashed line from the last position of A to the first position of B
    # for each confirmed link.
    for from_id, to_id in state.links:
        if from_id not in by_track or to_id not in by_track:
            continue
        _, fx, fy = by_track[from_id][-1]   # last frame of A
        _, tx, ty = by_track[to_id][0]      # first frame of B
        p1 = (int(fx * scale), int(fy * scale))
        p2 = (int(tx * scale), int(ty * scale))
        _draw_dashed_line(out, p1, p2, _COLOR_LINK_LINE, thickness=2, dash_len=10)

    return out


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 8,
) -> None:
    """Draw a dashed line between *p1* and *p2* on *img* in-place.

    Parameters
    ----------
    img : np.ndarray
        BGR image to draw on.
    p1, p2 : tuple[int, int]
        Start and end points.
    color : tuple[int, int, int]
        BGR color.
    thickness : int
        Line thickness.
    dash_len : int
        Length of each dash in pixels.
    """
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = max(int((dx ** 2 + dy ** 2) ** 0.5), 1)
    n_dashes = dist // (dash_len * 2) + 1
    for i in range(n_dashes):
        t0 = (i * 2 * dash_len) / dist
        t1 = min((i * 2 * dash_len + dash_len) / dist, 1.0)
        x0 = int(p1[0] + t0 * dx)
        y0 = int(p1[1] + t0 * dy)
        x1 = int(p1[0] + t1 * dx)
        y1 = int(p1[1] + t1 * dy)
        cv2.line(img, (x0, y0), (x1, y1), color, thickness, lineType=cv2.LINE_AA)


def _load_embryo_data(data_dir: str) -> list[tuple[int, float, float]]:
    """Load embryo positions and IDs from worm_index.csv.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list of (embryo_id, embryo_cx, embryo_cy)
        Only rows with a valid (non-negative) embryo_id are included.
        Returns an empty list if worm_index.csv does not exist.
    """
    p = path_worm_index(data_dir)
    if not p.exists():
        return []
    result: list[tuple[int, float, float]] = []
    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            eid = int(row['embryo_id'])
            if eid >= 0:
                result.append((eid, float(row['embryo_cx']), float(row['embryo_cy'])))
    return result


def _load_worm_id_map(data_dir: str) -> dict[int, int]:
    """Build a track_id → worm_id mapping from worm_tracks.csv.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    dict[int, int]
        Maps each tracker track_id to its assigned worm_id.
        Returns an empty dict if worm_tracks.csv does not exist.
    """
    p = path_worm_tracks(data_dir)
    if not p.exists():
        return {}
    mapping: dict[int, int] = {}
    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            mapping[int(row['track_id'])] = int(row['worm_id'])
    return mapping


def _draw_embryo_overlay(
    bgr: np.ndarray,
    embryos: list[tuple[int, float, float]],
    scale: float,
) -> np.ndarray:
    """Draw embryo ID crosshairs on *bgr*.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image (already scaled).
    embryos : list of (embryo_id, embryo_cx, embryo_cy)
        Embryo records loaded from worm_index.csv.
    scale : float
        Coordinate conversion factor (display / full-res).

    Returns
    -------
    np.ndarray
        BGR image with embryo markers drawn.
    """
    out = bgr.copy()
    arm = 8
    for eid, ecx, ecy in embryos:
        cx_d = int(ecx * scale)
        cy_d = int(ecy * scale)
        cv2.line(out, (cx_d - arm, cy_d), (cx_d + arm, cy_d),
                 _COLOR_EMBRYO, 1, lineType=cv2.LINE_AA)
        cv2.line(out, (cx_d, cy_d - arm), (cx_d, cy_d + arm),
                 _COLOR_EMBRYO, 1, lineType=cv2.LINE_AA)
        cv2.putText(out, f"E{eid}", (cx_d + arm + 2, cy_d - 4),
                    FONT, FONT_SCALE, _COLOR_EMBRYO, FONT_THICKNESS, cv2.LINE_AA)
    return out


def _make_info_panel(
    width: int,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    n_dets: Optional[int],
    show_tracks: bool,
    n_tracks: Optional[int],
    show_embryos: bool,
    n_embryos: int,
    show_worms: bool,
    n_worms: int,
    state: LinkState,
) -> np.ndarray:
    """Build the top status panel including link/selection state.

    Parameters
    ----------
    width : int
        Panel width in pixels.
    frame_idx : int
        Current frame index.
    n_frames : int
        Total frame count.
    img_shape : tuple of (H, W)
        Original image dimensions.
    show_rois : bool
        ROI overlay active.
    n_dets : int or None
        Detection count for this frame.
    show_tracks : bool
        Track overlay active.
    n_tracks : int or None
        Active track count for this frame.
    show_embryos : bool
        Embryo overlay active.
    n_embryos : int
        Total number of embryos loaded.
    show_worms : bool
        Worm ID label overlay active.
    n_worms : int
        Total number of worm-id mappings loaded.
    state : LinkState
        Current viewer state.

    Returns
    -------
    np.ndarray
        BGR info panel.
    """
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    h, w  = img_shape
    line1  = f"Frame: {frame_idx}/{n_frames - 1}  |  Image: {w}x{h}"

    roi_tag = f"ROIs: {'ON' if show_rois else 'OFF'}"
    if n_dets is not None:
        roi_tag += f" ({n_dets})"
    trk_tag = f"Tracks: {'ON' if show_tracks else 'OFF'}"
    if n_tracks is not None:
        trk_tag += f" ({n_tracks})"
    emb_tag = f"Embryos: {'ON' if show_embryos else 'OFF'} ({n_embryos})"
    wrm_tag = f"Worms: {'ON' if show_worms else 'OFF'} ({n_worms})"
    line2 = f"{roi_tag}  |  {trk_tag}  |  {emb_tag}  |  {wrm_tag}"

    if state.swap_mode:
        mode_str   = "SWAP"
        mode_color = _COLOR_SWAP_MODE
    elif state.link_mode:
        mode_str   = "LINK"
        mode_color = _COLOR_LINK_MODE
    elif state.pair_mode:
        mode_str   = "PAIR"
        mode_color = _COLOR_PAIR_MODE
    else:
        mode_str   = "NAV"
        mode_color = COLOR_TEXT
    sel_str = str(state.selected_id) if state.selected_id is not None else "none"
    pair_str = ""
    if state.pair_mode and state.pair_first is not None:
        pf, pt, _, _ = state.pair_first
        pair_str = f"  |  First pick: track {pt} @ frame {pf}"
    line3 = (f"Links: {len(state.links)}  |  Swaps: {len(state.swaps)}  |  "
             f"Selected: {sel_str}  |  Mode: {mode_str}{pair_str}")

    cv2.putText(panel, line1, (8, 14), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line2, (8, 30), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line3, (8, 46), FONT, FONT_SCALE, mode_color,
                FONT_THICKNESS, cv2.LINE_AA)
    return panel


def _make_side_panel(
    height: int,
    links: list[tuple[int, int]],
    swaps: list[tuple[int, int, int]],
) -> np.ndarray:
    """Build a right-side panel listing confirmed links and swaps.

    Parameters
    ----------
    height : int
        Panel height (should match the image region height).
    links : list of (from_id, to_id)
        Confirmed tracklet links.
    swaps : list of (frame_idx, track_a, track_b)
        Confirmed track-swap events.

    Returns
    -------
    np.ndarray
        BGR side panel.
    """
    panel = np.full((height, _SIDE_PANEL_W, 3), (25, 25, 25), dtype=np.uint8)

    # --- Links section ---
    cv2.putText(panel, "Links", (8, 18), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.line(panel, (4, 22), (_SIDE_PANEL_W - 4, 22), (80, 80, 80), 1)

    y = 40
    for a, b in links:
        if y + 10 > height:
            cv2.putText(panel, "...", (8, y), FONT, FONT_SCALE,
                        COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
            break
        color_a = _TRACK_COLORS[a % len(_TRACK_COLORS)]
        color_b = _TRACK_COLORS[b % len(_TRACK_COLORS)]
        cv2.putText(panel, f"{a}", (8, y), FONT, FONT_SCALE,
                    color_a, FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(panel, "->", (40, y), FONT, FONT_SCALE,
                    COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(panel, f"{b}", (68, y), FONT, FONT_SCALE,
                    color_b, FONT_THICKNESS, cv2.LINE_AA)
        y += 18

    # --- Swaps section ---
    y += 6  # small gap between sections
    if y + 20 < height:
        cv2.putText(panel, "Swaps", (8, y), FONT, FONT_SCALE, _COLOR_SWAP_MODE,
                    FONT_THICKNESS, cv2.LINE_AA)
        y += 6
        cv2.line(panel, (4, y), (_SIDE_PANEL_W - 4, y), (80, 80, 80), 1)
        y += 14

    for f, a, b in swaps:
        if y + 10 > height:
            cv2.putText(panel, "...", (8, y), FONT, FONT_SCALE,
                        COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
            break
        color_a = _TRACK_COLORS[a % len(_TRACK_COLORS)]
        color_b = _TRACK_COLORS[b % len(_TRACK_COLORS)]
        cv2.putText(panel, f"F:{f}", (8, y), FONT, FONT_SCALE,
                    COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(panel, f"{a}", (70, y), FONT, FONT_SCALE,
                    color_a, FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(panel, "<->", (96, y), FONT, FONT_SCALE,
                    COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
        cv2.putText(panel, f"{b}", (138, y), FONT, FONT_SCALE,
                    color_b, FONT_THICKNESS, cv2.LINE_AA)
        y += 18

    return panel


def _make_keymap_panel(width: int) -> np.ndarray:
    """Build the bottom keymap hint panel.

    Parameters
    ----------
    width : int
        Panel width in pixels.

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
    state: LinkState,
    embryos: list,
    show_embryos: bool,
    worm_id_map: dict,
    show_worms: bool,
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
        Detection data for this frame.
    show_tracks : bool
        Whether to draw track trails.
    by_frame, by_track : dicts
        Trajectory lookups.
    state : LinkState
        Current viewer state.
    embryos : list of (embryo_id, embryo_cx, embryo_cy)
        Embryo records from worm_index.csv.
    show_embryos : bool
        Whether to draw embryo position markers.
    worm_id_map : dict
        Maps track_id → worm_id from worm_tracks.csv.
    show_worms : bool
        Whether to draw worm ID labels on tracks.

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
        img_panel = _draw_tracks_with_links(
            img_panel, frame_idx, by_frame, by_track, scale, state,
            worm_id_map=worm_id_map, show_worms=show_worms,
        )

    if show_embryos and embryos:
        img_panel = _draw_embryo_overlay(img_panel, embryos, scale)

    disp_w = img_panel.shape[1]
    n_dets   = len(boxes) if boxes is not None else None
    n_tracks = len(by_frame.get(frame_idx, [])) if by_frame else None

    info_panel   = _make_info_panel(disp_w + _SIDE_PANEL_W,
                                    frame_idx, n_frames, img_shape,
                                    show_rois, n_dets, show_tracks, n_tracks,
                                    show_embryos, len(embryos),
                                    show_worms, len(worm_id_map), state)
    keymap_panel = _make_keymap_panel(disp_w + _SIDE_PANEL_W)
    side_panel   = _make_side_panel(img_panel.shape[0], state.links, state.swaps)

    body = np.concatenate([img_panel, side_panel], axis=1)
    return np.concatenate([info_panel, body, keymap_panel], axis=0)


# ---------------------------------------------------------------------------
# Trajectory preview
# ---------------------------------------------------------------------------

def _build_merged_trajectory(
    root_tid: int,
    by_track: dict,
    links: list[tuple[int, int]],
    swaps: list[tuple[int, int, int]],
) -> list[tuple[int, int, float, float]]:
    """Collect detections for the link chain containing *root_tid*.

    Only follows explicit links (tracklet merges added via pair or link mode).
    Swaps are identity corrections between separate worms and are intentionally
    excluded so the preview never crosses worm boundaries.

    Parameters
    ----------
    root_tid : int
        Any track in the link chain to preview.
    by_track : dict
        Per-track trajectory lookup (track_id → sorted list of (frame_idx, cx, cy)).
    links : list of (from_id, to_id)
        Confirmed tracklet links.
    swaps : list of (frame_idx, track_a, track_b)
        Unused — kept for a consistent call signature.

    Returns
    -------
    list of (frame_idx, track_id, cx, cy)
        All detections in the link chain, sorted by frame.
    """
    fwd: dict[int, int] = {a: b for a, b in links}
    bwd: dict[int, int] = {b: a for a, b in links}

    # Walk backward through links to the head of the chain.
    head = root_tid
    seen_h: set[int] = {head}
    while head in bwd and bwd[head] not in seen_h:
        head = bwd[head]
        seen_h.add(head)

    # Walk the full chain forward from head.
    chain: list[int] = []
    cur: Optional[int] = head
    seen_c: set[int] = set()
    while cur is not None and cur not in seen_c:
        chain.append(cur)
        seen_c.add(cur)
        cur = fwd.get(cur)

    rows: list[tuple[int, int, float, float]] = []
    for tid in chain:
        for f, cx, cy in by_track.get(tid, []):
            rows.append((f, tid, cx, cy))

    rows.sort(key=lambda r: r[0])
    return rows


def _show_trajectory_plot(
    root_tid: int,
    by_track: dict,
    links: list[tuple[int, int]],
    swaps: list[tuple[int, int, int]],
    img_shape: tuple[int, int],
) -> None:
    """Pop up a matplotlib figure showing the merged trajectory of *root_tid*.

    Parameters
    ----------
    root_tid : int
        Track ID whose merged trajectory to display.
    by_track : dict
        Per-track trajectory lookup.
    links : list of (from_id, to_id)
        Current links.
    swaps : list of (frame_idx, track_a, track_b)
        Current swaps.
    img_shape : tuple of (H, W)
        Full-resolution image dimensions (used to set axis limits).
    """
    rows = _build_merged_trajectory(root_tid, by_track, links, swaps)
    if not rows:
        print(f"No trajectory data for track {root_tid}")
        return

    frames = [r[0] for r in rows]
    xs     = [r[2] for r in rows]
    ys     = [r[3] for r in rows]
    tids   = [r[1] for r in rows]

    unique_tids = sorted(set(tids))
    cmap_t      = plt.cm.get_cmap("tab10", len(unique_tids))
    tid_color   = {t: cmap_t(i) for i, t in enumerate(unique_tids)}

    img_h, img_w = img_shape
    fig, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Merged trajectory — root track {root_tid}", fontsize=11)

    # Spatial path: scatter coloured by time; line drawn per track segment only
    # so tracks from different worms don't get connected across space.
    sc = ax_xy.scatter(xs, ys, c=frames, cmap="plasma", s=6, zorder=2)
    for t in unique_tids:
        seg_pts = [(xs[i], ys[i]) for i in range(len(tids)) if tids[i] == t]
        if len(seg_pts) >= 2:
            sx, sy = zip(*seg_pts)
            ax_xy.plot(sx, sy, lw=0.5, color="gray", zorder=1)
    ax_xy.set_xlim(0, img_w)
    ax_xy.set_ylim(img_h, 0)   # image y-axis is inverted
    ax_xy.set_xlabel("x (px)")
    ax_xy.set_ylabel("y (px)")
    ax_xy.set_title("Spatial path (colour = time)")
    plt.colorbar(sc, ax=ax_xy, label="frame")

    # x and y vs frame, segments coloured by track_id.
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
    cv2.imshow("Trajectory Preview", bgr)
    plt.close(fig)
    print(f"Trajectory preview: {len(rows)} detections across {len(unique_tids)} tracklet(s), "
          f"frames {frames[0]}–{frames[-1]}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the interactive tracklet-linking viewer."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-d", "--data-dir", dest="data_dir", required=True,
        help="Root data directory",
    )
    parser.add_argument(
        "--display-max", dest="display_max", type=int, default=DISPLAY_MAX,
        help=f"Maximum pixel dimension for display (default: {DISPLAY_MAX})",
    )
    parser.add_argument(
        "--zoom", dest="zoom", type=float, default=1.0,
        help="Display zoom factor relative to fit-to-screen (default: 1.0)",
    )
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

    print("  Loading trajectories from trajectories_linked.csv ...")
    by_frame, by_track = _load_trajectories_linked(data_dir)
    if by_track:
        print(f"  Loaded {len(by_track)} tracks across {len(by_frame)} frames")
    else:
        print("  No linked trajectories found — run the tracker first")

    track_bounds = _build_track_bounds(by_track)

    print("  Loading existing links and swaps ...")
    existing_links = _load_links(data_dir)
    existing_swaps = _load_swaps(data_dir)
    state = LinkState(links=existing_links, swaps=existing_swaps)
    if existing_links:
        print(f"  Loaded {len(existing_links)} existing links")
    if existing_swaps:
        print(f"  Loaded {len(existing_swaps)} existing swaps")

    print("  Loading embryo positions from worm_index.csv ...")
    embryos = _load_embryo_data(data_dir)
    if embryos:
        print(f"  Loaded {len(embryos)} embryo positions")
    else:
        print("  No embryo positions found (worm_index.csv absent or not yet run)")

    print("  Loading worm ID map from worm_tracks.csv ...")
    worm_id_map = _load_worm_id_map(data_dir)
    if worm_id_map:
        print(f"  Loaded worm IDs for {len(worm_id_map)} tracks")
    else:
        print("  No worm ID map found (worm_tracks.csv absent or not yet run)")

    frame_idx               = 0
    show_rois               = True
    show_tracks             = True
    show_embryos            = True
    show_worms              = True
    shift_held              = False
    boxes, masks, labels    = _load_detections(frame_idx, data_dir)

    # Mutable container for the current frame index and by_track passed to mouse callback.
    frame_ref: dict = {'frame_idx': frame_idx, 'by_track': by_track}

    cv2.namedWindow("link_tracklets", cv2.WINDOW_AUTOSIZE)
    cb = _make_mouse_cb(state, by_frame, scale, INFO_PANEL_HEIGHT)
    cv2.setMouseCallback("link_tracklets", cb, frame_ref)

    while True:
        if state.needs_redraw or True:  # always redraw; cheap at 30 fps
            canvas = _render(
                reader.get_frame(frame_idx), scale, frame_idx, n_frames,
                img_shape, show_rois, boxes, masks, labels,
                show_tracks, by_frame, by_track, state,
                embryos, show_embryos,
                worm_id_map, show_worms,
            )
            cv2.imshow("link_tracklets", canvas)
            state.needs_redraw = False

        raw_key = cv2.waitKey(30)
        if raw_key == -1:
            continue
        key = raw_key & 0xFF
        # On this Linux/X11 backend, Shift fires as a separate event (0xE1/0xE2).
        # Track it and apply uppercase on the following letter.
        if raw_key in (225, 226):   # Left / Right Shift keycodes
            shift_held = True
            continue
        if shift_held and ord('a') <= key <= ord('z'):
            key -= 32
        shift_held = False
        frame_ref['frame_idx'] = frame_idx

        if key in (KEY_QUIT, 27):
            if state.dirty:
                _save_links(data_dir, state.links)
                _save_swaps(data_dir, state.swaps)
                print(f"Auto-saved {len(state.links)} links and {len(state.swaps)} swaps")
            break

        elif key == KEY_SAVE:
            _save_links(data_dir, state.links)
            _save_swaps(data_dir, state.swaps)
            state.dirty = False
            print(f"Saved {len(state.links)} links and {len(state.swaps)} swaps")

        elif key == KEY_VIEW_TRAJECTORY:
            if state.selected_id is not None:
                _show_trajectory_plot(
                    state.selected_id, by_track,
                    state.links, state.swaps, img_shape,
                )
            else:
                print("Select a track first (click on it), then press v")

        elif key == KEY_TOGGLE_ROIS:
            show_rois = not show_rois

        elif key == KEY_TOGGLE_TRACKS:
            show_tracks = not show_tracks

        elif key == KEY_TOGGLE_EMBRYOS:
            show_embryos = not show_embryos

        elif key == KEY_TOGGLE_WORMS:
            show_worms = not show_worms

        elif key == KEY_NEXT_FRAME:
            frame_idx = min(frame_idx + 1, n_frames - 1)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_PREV_FRAME:
            frame_idx = max(frame_idx - 1, 0)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_NEXT_100:
            frame_idx = min(frame_idx + 100, n_frames - 1)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_PREV_100:
            frame_idx = max(frame_idx - 100, 0)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_TRACK_START:
            if state.selected_id is not None and state.selected_id in track_bounds:
                frame_idx = track_bounds[state.selected_id][0]
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_TRACK_END:
            if state.selected_id is not None and state.selected_id in track_bounds:
                frame_idx = track_bounds[state.selected_id][1]
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_LINK_MODE:
            state.link_mode = not state.link_mode
            state.swap_mode = False
            state.pair_mode = False
            state.pair_first = None
            state.selected_id = None

        elif key == KEY_SWAP_MODE:
            state.swap_mode = not state.swap_mode
            state.link_mode = False
            state.pair_mode = False
            state.pair_first = None
            state.selected_id = None

        elif key == KEY_PAIR_MODE:
            state.pair_mode = not state.pair_mode
            state.link_mode = False
            state.swap_mode = False
            state.pair_first = None
            state.selected_id = None

        elif key == KEY_CLEAR_SEL:
            state.selected_id = None
            state.link_mode = False
            state.swap_mode = False
            state.pair_mode = False
            state.pair_first = None

        elif key == KEY_UNDO:
            if state.pair_mode and state.pair_first is not None:
                # Cancel pending first pick without undoing a committed action.
                state.pair_first = None
                state.selected_id = None
                print("Pair: cancelled first pick")
            elif state.swap_mode and state.swaps:
                removed = state.swaps.pop()
                state.dirty = True
                print(f"Undid swap {removed[1]} <-> {removed[2]} at frame {removed[0]}")
            elif state.links:
                removed = state.links.pop()
                state.dirty = True
                print(f"Undid link {removed[0]} -> {removed[1]}")

    reader.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
