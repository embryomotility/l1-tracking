#!/usr/bin/env python3
"""
Keyboard- and mouse-driven OpenCV viewer for inspecting the aggregated worm
index produced by ``scripts/aggregate_embryo_tracks.py``.

Displays worm tracks keyed by ``worm_id`` (from ``worm_tracks.csv``),
overlays embryo centroid positions and hatch-event markers (from
``worm_index.csv`` / ``hatch_frames.json``), and shows per-worm metadata in a
side panel.  Click any visible track centroid to select that worm.

Usage
-----
    python viewer/worm_index.py -d <data_dir> [--display-max 1800] [--zoom 1.0]

Keybindings
-----------
    j / k   prev / next frame
    [ / ]   jump to first / last larval frame of the selected worm
    h       jump to hatch frame of the selected worm
    r       toggle ROI overlay (larval detections)
    t       toggle worm track overlay
    e       toggle embryo position overlay
    c       clear current selection
    q / Esc quit
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_embryo_hatch_frames, path_bf_pointer
from tracking.aux import path_worm_tracks, path_worm_index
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
KEY_QUIT          = ord("q")
KEY_PREV_FRAME    = ord("j")
KEY_NEXT_FRAME    = ord("k")
KEY_PREV_100      = ord("J")
KEY_NEXT_100      = ord("K")
KEY_PREV_100_ALT = ord(",")  # Shift is not reported by the Qt backend
KEY_NEXT_100_ALT = ord(".")
KEY_WORM_START    = ord("[")
KEY_WORM_END      = ord("]")
KEY_HATCH_FRAME   = ord("h")
KEY_TOGGLE_ROIS   = ord("r")
KEY_TOGGLE_TRACKS = ord("t")
KEY_TOGGLE_EMBRYOS = ord("e")
KEY_CLEAR_SEL     = ord("c")

KEYMAP_LABEL = (
    "j/k: prev/next  ,/.: -/+100  [/]: worm start/end  h: hatch frame  "
    "r: ROIs  t: tracks  e: embryos  c: clear  q: quit"
)

_SNAP_RADIUS_PX   = 20
_SIDE_PANEL_W     = 260

# Colors (BGR)
_COLOR_SELECTED     = (255, 255, 255)   # white ring for selected worm
_COLOR_EMBRYO       = (180, 180, 180)   # default embryo marker (unmatched)
_COLOR_HATCH_RING   = (0, 255, 200)     # teal ring at hatch frame ±5
_COLOR_LEFT_FOV     = (0, 100, 255)     # orange dot for worms that left FOV
_COLOR_FOV_RETURN   = (255, 100, 0)     # blue dot for FOV re-entries
_COLOR_UNMATCHED    = (120, 120, 120)   # gray for embryo_id == -1 tracks

# Frames either side of hatch_frame to show the hatch-ring indicator.
_HATCH_RING_WINDOW = 5


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class ViewerState:
    """Mutable viewer state shared between the main loop and mouse callback."""
    selected_worm_id: Optional[int] = None
    needs_redraw: bool = False


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _load_worm_tracks(
    data_dir: str,
) -> tuple[dict, dict]:
    """Load worm_tracks.csv into per-frame and per-worm lookups.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple of (by_frame, by_worm)
        ``by_frame``: frame_idx → list of (worm_id, cx, cy, occluded)
        ``by_worm``:  worm_id  → list of (frame_idx, cx, cy) sorted by frame
    """
    p = path_worm_tracks(data_dir)
    by_frame: dict[int, list] = defaultdict(list)
    by_worm:  dict[int, list] = defaultdict(list)

    if not p.exists():
        return by_frame, by_worm

    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            fidx     = int(row['frame_idx'])
            wid      = int(row['worm_id'])
            cx       = float(row['cx'])
            cy       = float(row['cy'])
            occluded = row['occluded'].strip().lower() in ('1', 'true', 'yes')
            by_frame[fidx].append((wid, cx, cy, occluded))
            by_worm[wid].append((fidx, cx, cy))

    for wid in by_worm:
        by_worm[wid].sort(key=lambda t: t[0])

    return by_frame, by_worm


def _load_worm_index(
    data_dir: str,
) -> dict[int, dict]:
    """Load worm_index.csv into a worm_id-keyed dict.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    dict[int, dict]
        Maps worm_id → row dict with all worm_index columns.
    """
    p = path_worm_index(data_dir)
    index: dict[int, dict] = {}
    if not p.exists():
        return index

    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            index[int(row['worm_id'])] = row

    return index


def _load_embryo_positions(
    data_dir: str,
) -> list[dict]:
    """Load embryo centroid records from hatch_frames.json.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    list[dict]
        Each entry: roi_id, cx, cy, hatching_at_frame.
        Returns empty list if file is absent.
    """
    p = path_embryo_hatch_frames(data_dir)
    if not p.exists():
        return []
    with open(p) as fh:
        data = json.load(fh)
    for entry in data:
        if entry.get('hatching_at_frame') is None:
            entry['hatching_at_frame'] = -1
    return data


def _build_worm_bounds(
    by_worm: dict,
    worm_index: dict[int, dict],
) -> dict[int, tuple[int, int, int]]:
    """Return (first_frame, last_frame, hatch_frame) per worm.

    Parameters
    ----------
    by_worm : dict
        Per-worm trajectory list.
    worm_index : dict[int, dict]
        Worm-index rows.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        worm_id → (first_larval_frame, last_larval_frame, hatch_frame)
    """
    result: dict[int, tuple[int, int, int]] = {}
    for wid, pts in by_worm.items():
        first = pts[0][0]
        last  = pts[-1][0]
        hatch = -1
        if wid in worm_index:
            hatch = int(worm_index[wid].get('hatch_frame', -1) or -1)
        result[wid] = (first, last, hatch)
    return result


# ---------------------------------------------------------------------------
# Mouse callback
# ---------------------------------------------------------------------------

def _make_mouse_cb(
    state: ViewerState,
    by_frame: dict,
    scale: float,
    info_panel_h: int,
) -> callable:
    """Return a mouse callback for worm selection by click.

    Parameters
    ----------
    state : ViewerState
        Shared viewer state (modified on click).
    by_frame : dict
        Per-frame worm centroid lookup.
    scale : float
        Display-to-full-res scale factor.
    info_panel_h : int
        Height of the info panel above the image (offsets y clicks).

    Returns
    -------
    callable
        OpenCV mouse callback.
    """
    def _cb(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        img_x = x / scale
        img_y = (y - info_panel_h) / scale

        frame_idx: int = param['frame_idx']
        entries = by_frame.get(frame_idx, [])
        if not entries:
            return

        best_wid, best_dist = None, float('inf')
        for wid, cx, cy, _ in entries:
            d = ((cx - img_x) ** 2 + (cy - img_y) ** 2) ** 0.5
            if d < best_dist:
                best_dist = d
                best_wid  = wid

        if best_dist > _SNAP_RADIUS_PX / scale:
            return

        state.selected_worm_id = best_wid
        state.needs_redraw = True

    return _cb


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _worm_color(worm_id: int, worm_index: dict[int, dict]) -> tuple[int, int, int]:
    """Return the display color for *worm_id*.

    Unmatched worms (embryo_id == -1) get a gray color; others use the
    standard palette cycled by worm_id.

    Parameters
    ----------
    worm_id : int
    worm_index : dict[int, dict]

    Returns
    -------
    tuple[int, int, int]
        BGR color.
    """
    row = worm_index.get(worm_id)
    if row is not None and int(row.get('embryo_id', -1)) == -1:
        return _COLOR_UNMATCHED
    return _TRACK_COLORS[worm_id % len(_TRACK_COLORS)]


def _draw_worm_tracks(
    bgr: np.ndarray,
    frame_idx: int,
    by_frame: dict,
    by_worm: dict,
    scale: float,
    state: ViewerState,
    worm_index: dict[int, dict],
    trail_len: int = _TRAIL_LEN,
) -> np.ndarray:
    """Draw worm track trails, centroids, worm_id labels, and selection ring.

    Parameters
    ----------
    bgr : np.ndarray
        Scaled BGR display image.
    frame_idx : int
        Current frame index.
    by_frame : dict
        Per-frame worm centroid lookup.
    by_worm : dict
        Per-worm trajectory lookup.
    scale : float
        Coordinate conversion factor.
    state : ViewerState
        Current viewer state.
    worm_index : dict[int, dict]
        Worm metadata for color decisions.
    trail_len : int
        Frames of trail to draw.

    Returns
    -------
    np.ndarray
        BGR image with overlays.
    """
    out = bgr.copy()
    current = by_frame.get(frame_idx, [])

    for wid, cx, cy, occluded in current:
        color = _worm_color(wid, worm_index)

        trail = [(int(x * scale), int(y * scale))
                 for f, x, y in by_worm[wid]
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
        cv2.putText(out, str(wid), (cx_d + 7, cy_d - 4),
                    FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)

        # FOV-exit / re-entry dot in corner.
        row = worm_index.get(wid, {})
        if int(row.get('left_fov', 0)):
            cv2.circle(out, (cx_d - 8, cy_d - 8), 3, _COLOR_LEFT_FOV, -1)
        if int(row.get('fov_return', 0)):
            cv2.circle(out, (cx_d - 8, cy_d - 8), 3, _COLOR_FOV_RETURN, -1)

        if wid == state.selected_worm_id:
            cv2.circle(out, (cx_d, cy_d), 10, _COLOR_SELECTED, 2, lineType=cv2.LINE_AA)

    return out


def _draw_embryo_positions(
    bgr: np.ndarray,
    embryos: list[dict],
    worm_index: dict[int, dict],
    scale: float,
    frame_idx: int,
) -> np.ndarray:
    """Draw embryo centroid markers and hatch-event rings.

    Each embryo is drawn as a small cross at its fixed frame-0 position.
    If the current frame is within *_HATCH_RING_WINDOW* frames of the embryo's
    hatch_frame, a teal ring is drawn to highlight the event.

    Parameters
    ----------
    bgr : np.ndarray
        Scaled BGR display image.
    embryos : list[dict]
        Records from hatch_frames.json.
    worm_index : dict[int, dict]
        Used to look up the matching worm_id for color selection.
    scale : float
        Coordinate conversion factor.
    frame_idx : int
        Current frame index.

    Returns
    -------
    np.ndarray
        BGR image with embryo overlays.
    """
    out = bgr.copy()

    # Build roi_id → matched worm_id (if any).
    roi_to_worm: dict[int, int] = {}
    for wid, row in worm_index.items():
        eid = int(row.get('embryo_id', -1))
        if eid >= 0:
            roi_to_worm[eid] = wid

    for emb in embryos:
        roi_id  = emb['roi_id']
        ecx_d   = int(float(emb['cx']) * scale)
        ecy_d   = int(float(emb['cy']) * scale)
        hatch_f = int(emb.get('hatching_at_frame', -1) or -1)

        wid   = roi_to_worm.get(roi_id)
        color = _worm_color(wid, worm_index) if wid is not None else _COLOR_EMBRYO

        # Draw cross marker.
        arm = 6
        cv2.line(out, (ecx_d - arm, ecy_d), (ecx_d + arm, ecy_d),
                 color, 1, lineType=cv2.LINE_AA)
        cv2.line(out, (ecx_d, ecy_d - arm), (ecx_d, ecy_d + arm),
                 color, 1, lineType=cv2.LINE_AA)

        # Hatch-ring indicator when near the hatch event.
        if hatch_f >= 0 and abs(frame_idx - hatch_f) <= _HATCH_RING_WINDOW:
            cv2.circle(out, (ecx_d, ecy_d), 14, _COLOR_HATCH_RING, 2,
                       lineType=cv2.LINE_AA)
            label = f"H:{hatch_f}"
            cv2.putText(out, label, (ecx_d + 8, ecy_d - 8),
                        FONT, FONT_SCALE, _COLOR_HATCH_RING, FONT_THICKNESS,
                        cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Panel builders
# ---------------------------------------------------------------------------

def _make_info_panel(
    width: int,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    n_dets: Optional[int],
    show_tracks: bool,
    n_worms: Optional[int],
    show_embryos: bool,
    state: ViewerState,
) -> np.ndarray:
    """Build the top status panel.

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
        Worm track overlay active.
    n_worms : int or None
        Active worm count in this frame.
    show_embryos : bool
        Embryo overlay active.
    state : ViewerState
        Current viewer state.

    Returns
    -------
    np.ndarray
        BGR info panel.
    """
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    h, w  = img_shape
    line1 = f"Frame: {frame_idx}/{n_frames - 1}  |  Image: {w}x{h}"

    roi_tag = f"ROIs: {'ON' if show_rois else 'OFF'}"
    if n_dets is not None:
        roi_tag += f" ({n_dets})"
    trk_tag = f"Tracks: {'ON' if show_tracks else 'OFF'}"
    if n_worms is not None:
        trk_tag += f" ({n_worms})"
    emb_tag = f"Embryos: {'ON' if show_embryos else 'OFF'}"
    line2 = f"{roi_tag}  |  {trk_tag}  |  {emb_tag}"

    sel_str = str(state.selected_worm_id) if state.selected_worm_id is not None else "none"
    line3   = f"Selected worm: {sel_str}"

    cv2.putText(panel, line1, (8, 14), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line2, (8, 30), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line3, (8, 46), FONT, FONT_SCALE, COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    return panel


def _make_side_panel(
    height: int,
    frame_idx: int,
    by_frame: dict,
    worm_index: dict[int, dict],
    state: ViewerState,
) -> np.ndarray:
    """Build the right-side panel showing selected worm details and frame list.

    Parameters
    ----------
    height : int
        Panel height.
    frame_idx : int
        Current frame index.
    by_frame : dict
        Per-frame worm lookup.
    worm_index : dict[int, dict]
        Worm metadata.
    state : ViewerState
        Current viewer state.

    Returns
    -------
    np.ndarray
        BGR side panel.
    """
    panel = np.full((height, _SIDE_PANEL_W, 3), (25, 25, 25), dtype=np.uint8)
    y = 18

    # --- Selected worm section ---
    wid = state.selected_worm_id
    if wid is not None and wid in worm_index:
        row   = worm_index[wid]
        color = _worm_color(wid, worm_index)

        cv2.putText(panel, f"Worm {wid}", (8, y), FONT, FONT_SCALE,
                    color, FONT_THICKNESS, cv2.LINE_AA)
        y += 4
        cv2.line(panel, (4, y), (_SIDE_PANEL_W - 4, y), (80, 80, 80), 1)
        y += 14

        def _row(label: str, val: str) -> None:
            nonlocal y
            if y + 10 > height:
                return
            cv2.putText(panel, f"{label}:", (8, y), FONT, FONT_SCALE,
                        (150, 150, 150), FONT_THICKNESS, cv2.LINE_AA)
            cv2.putText(panel, val, (80, y), FONT, FONT_SCALE,
                        COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
            y += 16

        eid     = int(row.get('embryo_id', -1))
        hatch   = int(row.get('hatch_frame', -1) or -1)
        ecx     = row.get('embryo_cx', '-')
        ecy     = row.get('embryo_cy', '-')
        first   = row.get('first_larval_frame', '-')
        last    = row.get('last_larval_frame', '-')

        _row("embryo",  str(eid) if eid >= 0 else "none")
        _row("hatch",   str(hatch) if hatch >= 0 else "none")
        if eid >= 0:
            _row("emb pos", f"({ecx},{ecy})")
        _row("frames",  f"{first} - {last}")

        # Flags row.
        flags: list[str] = []
        if int(row.get('pre_existing', 0)):
            flags.append("PRE")
        if int(row.get('left_fov', 0)):
            flags.append("L-FOV")
        if int(row.get('fov_return', 0)):
            flags.append("R-FOV")
        n_spur = int(row.get('n_spurious_tracks', 0))
        if n_spur:
            flags.append(f"spur:{n_spur}")
        if flags and y + 10 < height:
            cv2.putText(panel, " ".join(flags), (8, y), FONT, FONT_SCALE,
                        (100, 200, 100), FONT_THICKNESS, cv2.LINE_AA)
            y += 16

        y += 8
        cv2.line(panel, (4, y), (_SIDE_PANEL_W - 4, y), (60, 60, 60), 1)
        y += 12
    else:
        cv2.putText(panel, "No worm selected", (8, y), FONT, FONT_SCALE,
                    (120, 120, 120), FONT_THICKNESS, cv2.LINE_AA)
        y += 10
        cv2.line(panel, (4, y), (_SIDE_PANEL_W - 4, y), (60, 60, 60), 1)
        y += 14

    # --- Worms in current frame ---
    if y + 20 < height:
        cv2.putText(panel, "This frame", (8, y), FONT, FONT_SCALE,
                    (150, 150, 150), FONT_THICKNESS, cv2.LINE_AA)
        y += 6
        cv2.line(panel, (4, y), (_SIDE_PANEL_W - 4, y), (60, 60, 60), 1)
        y += 12

    present = by_frame.get(frame_idx, [])
    for wid_f, cx, cy, occluded in sorted(present, key=lambda e: e[0]):
        if y + 10 > height:
            cv2.putText(panel, "...", (8, y), FONT, FONT_SCALE,
                        COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
            break
        color = _worm_color(wid_f, worm_index)
        marker = "~" if occluded else " "
        cv2.putText(panel, f"{marker}{wid_f}", (8, y), FONT, FONT_SCALE,
                    color, FONT_THICKNESS, cv2.LINE_AA)
        y += 16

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
    show_embryos: bool,
    by_frame: dict,
    by_worm: dict,
    worm_index: dict[int, dict],
    embryos: list[dict],
    state: ViewerState,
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
        Draw larval detection overlays.
    boxes, masks, labels : arrays or None
        Per-frame detection data.
    show_tracks : bool
        Draw worm track trails.
    show_embryos : bool
        Draw embryo centroid markers.
    by_frame, by_worm : dicts
        Worm trajectory lookups.
    worm_index : dict[int, dict]
        Worm metadata.
    embryos : list[dict]
        Embryo hatch-frame records.
    state : ViewerState
        Current viewer state.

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

    img_panel = bgr_scaled
    if show_rois and boxes is not None and len(boxes) > 0:
        img_panel = _draw_detections(img_panel, boxes, masks, labels, scale)
    if show_embryos and embryos:
        img_panel = _draw_embryo_positions(img_panel, embryos, worm_index,
                                           scale, frame_idx)
    if show_tracks:
        img_panel = _draw_worm_tracks(img_panel, frame_idx, by_frame, by_worm,
                                      scale, state, worm_index)

    disp_w   = img_panel.shape[1]
    n_dets   = len(boxes) if boxes is not None else None
    n_worms  = len(by_frame.get(frame_idx, [])) if by_frame else None

    info_panel   = _make_info_panel(disp_w + _SIDE_PANEL_W,
                                    frame_idx, n_frames, img_shape,
                                    show_rois, n_dets, show_tracks, n_worms,
                                    show_embryos, state)
    keymap_panel = _make_keymap_panel(disp_w + _SIDE_PANEL_W)
    side_panel   = _make_side_panel(img_panel.shape[0], frame_idx,
                                    by_frame, worm_index, state)

    body = np.concatenate([img_panel, side_panel], axis=1)
    return np.concatenate([info_panel, body, keymap_panel], axis=0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the interactive worm-index viewer."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '-d', '--data-dir', dest='data_dir', required=True,
        help='Root data directory',
    )
    parser.add_argument(
        '--display-max', dest='display_max', type=int, default=DISPLAY_MAX,
        help=f'Maximum pixel dimension for display (default: {DISPLAY_MAX})',
    )
    parser.add_argument(
        '--zoom', dest='zoom', type=float, default=1.0,
        help='Display zoom factor relative to fit-to-screen (default: 1.0)',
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

    print("  Loading worm tracks from worm_tracks.csv ...")
    by_frame, by_worm = _load_worm_tracks(data_dir)
    if by_worm:
        print(f"  Loaded {len(by_worm)} worms across {len(by_frame)} frames")
    else:
        print("  No worm_tracks.csv found — run aggregate_embryo_tracks.py first")

    print("  Loading worm index from worm_index.csv ...")
    worm_index = _load_worm_index(data_dir)
    if worm_index:
        print(f"  Loaded index for {len(worm_index)} worms")

    print("  Loading embryo positions from hatch_frames.json ...")
    embryos = _load_embryo_positions(data_dir)
    if embryos:
        print(f"  Loaded {len(embryos)} embryo records")

    worm_bounds = _build_worm_bounds(by_worm, worm_index)

    frame_idx            = 0
    show_rois            = True
    show_tracks          = True
    show_embryos         = True
    boxes, masks, labels = _load_detections(frame_idx, data_dir)
    state                = ViewerState()
    frame_ref: dict      = {'frame_idx': frame_idx}

    cv2.namedWindow("worm_index", cv2.WINDOW_AUTOSIZE)
    cb = _make_mouse_cb(state, by_frame, scale, INFO_PANEL_HEIGHT)
    cv2.setMouseCallback("worm_index", cb, frame_ref)

    while True:
        canvas = _render(
            reader.get_frame(frame_idx), scale, frame_idx, n_frames,
            img_shape, show_rois, boxes, masks, labels,
            show_tracks, show_embryos,
            by_frame, by_worm, worm_index, embryos, state,
        )
        cv2.imshow("worm_index", canvas)
        state.needs_redraw = False

        key = cv2.waitKey(30) & 0xFF
        frame_ref['frame_idx'] = frame_idx

        if key in (KEY_QUIT, 27):
            break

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

        elif key == KEY_WORM_START:
            if state.selected_worm_id in worm_bounds:
                frame_idx = worm_bounds[state.selected_worm_id][0]
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_WORM_END:
            if state.selected_worm_id in worm_bounds:
                frame_idx = worm_bounds[state.selected_worm_id][1]
                boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_HATCH_FRAME:
            if state.selected_worm_id in worm_bounds:
                hatch_f = worm_bounds[state.selected_worm_id][2]
                if hatch_f >= 0:
                    frame_idx = hatch_f
                    boxes, masks, labels = _load_detections(frame_idx, data_dir)

        elif key == KEY_TOGGLE_ROIS:
            show_rois = not show_rois

        elif key == KEY_TOGGLE_TRACKS:
            show_tracks = not show_tracks

        elif key == KEY_TOGGLE_EMBRYOS:
            show_embryos = not show_embryos

        elif key == KEY_CLEAR_SEL:
            state.selected_worm_id = None

    reader.close()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
