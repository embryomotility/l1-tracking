#!/usr/bin/env python3
"""
Interactive tool for adding missing larval detections to flagged frames.

Loads only frames flagged by ``viewer/flag_detections.py`` (reads
``<data_dir>/processing/flagged_frames.json``).  Navigate between flagged
frames with j/k.

**Adding a detection (draw mode — default):**
- *Click-drag* to draw a bounding box around a larva.
- *Click* (without dragging) to place an 80×80 box centred on the click point.
- An Otsu threshold mask is computed automatically on commit.

**Editing a mask (brush mode — press 'e'):**
- Click near a drawn box to select it (yellow highlight).
- Left-click-drag to paint mask pixels ON (green cursor).
- Right-click-drag to paint mask pixels OFF (red cursor).
- Press 'e' again to return to draw mode.
- ``[`` / ``]`` decrease / increase brush radius.

**Other keys:**
- ``t`` — toggle mask overlay.
- ``u`` — undo last drawn box (draw mode only).

All drawn boxes and masks are written to::

    <data_dir>/processing/larval/rois/rois_{:04d}.npy
    <data_dir>/processing/larval/masks/masks_{:04d}.json
    <data_dir>/processing/larval/labels/labels_{:04d}.npy

Usage:
    python viewer/add_detections.py -d <data_dir> [--sample N] [--seed SEED]
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import (
    path_bf_pointer,
    path_flagged_frames,
    path_larval_labels,
    path_larval_masks,
    path_larval_rois,
)
from tracking.detection import decode_masks_list, encode_masks_list, tighten_boxes
from viewer.tracks import (
    FrameReader,
    _normalize_frame,
    COLOR_BG,
    COLOR_TEXT,
    DISPLAY_MAX,
    FONT,
    FONT_SCALE,
    FONT_THICKNESS,
    INFO_PANEL_HEIGHT,
    KEYMAP_HEIGHT,
)
from pipemanager.imgstruct import NDTiffGrid

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KEY_QUIT          = ord("q")
KEY_PREV_FRAME    = ord("j")
KEY_NEXT_FRAME    = ord("k")
KEY_PREV_100      = ord("J")
KEY_NEXT_100      = ord("K")
KEY_PREV_100_ALT = ord(",")  # Shift is not reported by the Qt backend
KEY_NEXT_100_ALT = ord(".")
KEY_TOGGLE_MASKS  = ord("t")
KEY_BRUSH_MODE    = ord("e")
KEY_BRUSH_BIGGER  = ord("]")
KEY_BRUSH_SMALLER = ord("[")
KEY_SAVE          = ord("s")
KEY_UNDO          = ord("u")
KEY_CLEAR_MASK    = ord("x")
KEY_BRUSH_TOGGLE  = ord("w")
KEY_RETHRESHOLD   = ord("a")
KEY_DELETE_BOX    = ord("d")

KEYMAP_LABEL = (
    "j/k: flagged  ,/.: -/+100  t: masks  e: brush  w: paint/erase  "
    "[/]: brush size  a: re-threshold  x: clear mask  d: delete box  "
    "u: undo  s: save  q: quit"
)

COLOR_PENDING     = (255,   0, 255)   # magenta — drawn box outline
COLOR_DRAG        = (  0, 255, 255)   # yellow  — live drag rectangle
COLOR_MASK_FILL   = (200,  80, 255)   # purple  — mask fill overlay
COLOR_SELECTED    = (  0, 255, 255)   # yellow  — selected box in brush mode
COLOR_BRUSH_ADD   = (  0, 255,   0)   # green   — brush cursor (paint)
COLOR_BRUSH_ERASE = (  0,   0, 255)   # red     — brush cursor (erase)

DRAG_THRESHOLD       = 8    # display px; below this a drag is treated as a click
CLICK_ROI_HALF       = 40   # half-size for click-placed boxes (full-res px)
BRUSH_RADIUS_DEFAULT = 10   # full-res px
BRUSH_RADIUS_MIN     = 3
BRUSH_RADIUS_STEP    = 5
SELECT_RADIUS_DISP   = 80   # display px; max distance to select a box in brush mode

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DrawnBox:
    """A manually drawn larval detection bounding box with an optional mask.

    Attributes
    ----------
    x1_full, y1_full, x2_full, y2_full : int
        Bounding box corners in full-resolution image coordinates.
    label : int
        Class label (2 = larva in the combined pipeline label space).
    mask : np.ndarray or None
        Binary uint8 mask of shape ``(box_h, box_w)``, where box_h =
        ``y2_full - y1_full`` and box_w = ``x2_full - x1_full``.  Auto-filled
        by Otsu thresholding on commit; editable in brush mode.
    """
    x1_full: int
    y1_full: int
    x2_full: int
    y2_full: int
    label: int = 2
    mask: Optional[np.ndarray] = None


@dataclass
class AppState:
    """Unified mutable state shared between the mouse callback and the main loop.

    Attributes
    ----------
    committed_boxes : list of DrawnBox
        Boxes finalised for the current frame, not yet saved to disk.
    needs_redraw : bool
        Set by the mouse callback to request a canvas refresh.
    is_dragging : bool
        ``True`` while left button is held in draw mode.
    start_display : tuple or None
        Display-coordinate ``(x, y)`` of the mouse-down event in draw mode.
    current_display : tuple or None
        Display-coordinate ``(x, y)`` of the last mouse position in draw mode.
    brush_mode : bool
        When ``True``, mouse events drive brush painting instead of drawing.
    selected_box_idx : int or None
        Index into ``committed_boxes`` of the box selected for brush editing.
    is_painting : bool
        Left button held in brush mode.
    brush_paint_value : int
        1 to paint foreground, 0 to erase; toggled with 'w'.
    brush_radius : int
        Brush radius in full-resolution pixels.
    brush_display_pos : tuple or None
        Last mouse position in display coordinates, for cursor rendering.
    show_masks : bool
        Whether to draw mask overlays on drawn boxes.
    scale : float
        Display-to-full-res scale factor.
    img_h : int
        Full-resolution image height.
    img_w : int
        Full-resolution image width.
    current_frame : np.ndarray or None
        Most recent raw frame; used for auto-thresholding on box commit.
    """
    committed_boxes: list = field(default_factory=list)
    needs_redraw: bool = False
    dirty: bool = False
    # Draw mode
    is_dragging: bool = False
    start_display: Optional[tuple[int, int]] = None
    current_display: Optional[tuple[int, int]] = None
    # Brush mode
    brush_mode: bool = False
    selected_box_idx: Optional[int] = None
    is_painting: bool = False
    brush_paint_value: int = 1   # 1 = paint ON, 0 = erase; toggled with 'w'
    brush_radius: int = BRUSH_RADIUS_DEFAULT
    brush_display_pos: Optional[tuple[int, int]] = None
    # Display / geometry
    show_masks: bool = True
    scale: float = 1.0
    img_h: int = 2048
    img_w: int = 2048
    current_frame: Optional[np.ndarray] = None

# ---------------------------------------------------------------------------
# Mask helpers
# ---------------------------------------------------------------------------

def _tighten_box_and_mask(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    mask: np.ndarray,
) -> tuple[int, int, int, int, np.ndarray]:
    """Return tight box coordinates and the mask trimmed to those coordinates.

    If the mask is empty (all zeros) the original box and mask are returned
    unchanged.

    Parameters
    ----------
    x1, y1, x2, y2 : int
        Original bounding box in full-resolution image coordinates.
    mask : np.ndarray
        Binary uint8 mask of shape ``(y2-y1, x2-x1)``.

    Returns
    -------
    tuple of (tx1, ty1, tx2, ty2, trimmed_mask)
        Tight box corners and the mask cropped to the tight region.
    """
    if not mask.any():
        return x1, y1, x2, y2, mask
    tight = tighten_boxes(
        np.array([[x1, y1, x2, y2]], dtype=np.int32),
        mask[np.newaxis],
    )[0]
    tx1, ty1, tx2, ty2 = int(tight[0]), int(tight[1]), int(tight[2]), int(tight[3])
    rel_y0, rel_x0 = ty1 - y1, tx1 - x1
    trimmed = mask[rel_y0: rel_y0 + (ty2 - ty1), rel_x0: rel_x0 + (tx2 - tx1)]
    return tx1, ty1, tx2, ty2, trimmed


def _auto_threshold_roi(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> np.ndarray:
    """Return an Otsu-thresholded binary mask for the ROI defined by *x1..y2*.

    The crop is normalised to uint8, then Otsu inverted threshold is applied
    (worms are dark on a bright background, so dark pixels → foreground=1).
    Returns an all-zeros mask when the crop is uniform or empty.

    Parameters
    ----------
    frame : np.ndarray
        Full-resolution raw frame (any numeric dtype).
    x1, y1, x2, y2 : int
        Bounding box corners in full-resolution image coordinates.

    Returns
    -------
    np.ndarray
        Binary uint8 mask of shape ``(y2-y1, x2-x1)``.
    """
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((max(y2 - y1, 1), max(x2 - x1, 1)), dtype=np.uint8)
    gray = _normalize_frame(crop)
    if int(gray.max()) == int(gray.min()):
        return np.zeros_like(gray, dtype=np.uint8)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask.astype(np.uint8)


def _select_nearest_box(
    state: AppState,
    x_disp: int,
    y_in_frame_disp: int,
) -> None:
    """Select the committed box nearest to *(x_disp, y_in_frame_disp)*.

    Updates ``state.selected_box_idx``.  Deselects (sets to ``None``) when no
    box centre is within ``SELECT_RADIUS_DISP`` display pixels.

    Parameters
    ----------
    state : AppState
        Shared application state.
    x_disp : int
        Horizontal display coordinate of the click.
    y_in_frame_disp : int
        Vertical display coordinate within the frame panel (info-panel offset
        already subtracted).
    """
    best_idx = None
    best_dist = SELECT_RADIUS_DISP
    for i, b in enumerate(state.committed_boxes):
        cx_d = (b.x1_full + b.x2_full) / 2 * state.scale
        cy_d = (b.y1_full + b.y2_full) / 2 * state.scale
        dist = ((x_disp - cx_d) ** 2 + (y_in_frame_disp - cy_d) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    state.selected_box_idx = best_idx
    state.needs_redraw = True


def _paint_mask(
    state: AppState,
    x_disp: int,
    y_in_frame_disp: int,
    paint_value: int,
) -> None:
    """Paint a filled circle onto the selected box's mask.

    Coordinates are converted from display space to box-relative full-res
    coordinates before painting.

    Parameters
    ----------
    state : AppState
        Shared application state.  ``selected_box_idx`` must be set.
    x_disp : int
        Horizontal display coordinate.
    y_in_frame_disp : int
        Vertical display coordinate within the frame panel.
    paint_value : int
        1 to add pixels, 0 to erase.
    """
    idx = state.selected_box_idx
    if idx is None or idx >= len(state.committed_boxes):
        return
    box = state.committed_boxes[idx]
    if box.mask is None:
        return

    fx = int(round(x_disp / state.scale))
    fy = int(round(y_in_frame_disp / state.scale))
    mx = fx - box.x1_full
    my = fy - box.y1_full

    if not box.mask.flags['C_CONTIGUOUS']:
        box.mask = np.ascontiguousarray(box.mask)
    cv2.circle(box.mask, (mx, my), state.brush_radius, paint_value, -1)
    np.clip(box.mask, 0, 1, out=box.mask)
    state.dirty = True
    state.needs_redraw = True

# ---------------------------------------------------------------------------
# Mouse callback
# ---------------------------------------------------------------------------

def make_mouse_cb(state: AppState):
    """Return an OpenCV mouse callback that handles both draw and brush modes.

    In **draw mode** (default), left-click places an 80×80 box; left-click-drag
    draws a custom box.  An Otsu mask is computed automatically on commit.

    In **brush mode** (toggled with 'e'), left-click selects the nearest box;
    left-drag paints mask pixels ON; right-drag paints them OFF.

    Parameters
    ----------
    state : AppState
        Shared mutable state updated by the callback.

    Returns
    -------
    callable
        OpenCV mouse callback ``(event, x, y, flags, param)``.
    """
    def mouse_cb(event: int, x: int, y: int, flags: int, param: object) -> None:
        if state.brush_mode:
            state.brush_display_pos = (x, y)
            y_fr = y - INFO_PANEL_HEIGHT
            if y_fr < 0:
                return

            if event == cv2.EVENT_LBUTTONDOWN:
                if state.selected_box_idx is None:
                    _select_nearest_box(state, x, y_fr)
                else:
                    state.is_painting = True
                    _paint_mask(state, x, y_fr, state.brush_paint_value)

            elif event == cv2.EVENT_LBUTTONUP:
                state.is_painting = False

            elif event == cv2.EVENT_MOUSEMOVE:
                state.needs_redraw = True
                if state.is_painting:
                    _paint_mask(state, x, y_fr, state.brush_paint_value)

        else:  # draw mode
            if event == cv2.EVENT_LBUTTONDOWN:
                state.is_dragging = True
                state.start_display = (x, y)
                state.current_display = (x, y)

            elif event == cv2.EVENT_MOUSEMOVE and state.is_dragging:
                state.current_display = (x, y)
                state.needs_redraw = True

            elif event == cv2.EVENT_LBUTTONUP and state.is_dragging:
                state.is_dragging = False
                x0d, y0d = state.start_display
                drag_dist = abs(x - x0d) + abs(y - y0d)

                if drag_dist < DRAG_THRESHOLD:
                    cx = int(round(x / state.scale))
                    cy = int(round((y - INFO_PANEL_HEIGHT) / state.scale))
                    cx = max(CLICK_ROI_HALF, min(state.img_w - CLICK_ROI_HALF, cx))
                    cy = max(CLICK_ROI_HALF, min(state.img_h - CLICK_ROI_HALF, cy))
                    box = DrawnBox(
                        x1_full=cx - CLICK_ROI_HALF,
                        y1_full=cy - CLICK_ROI_HALF,
                        x2_full=cx + CLICK_ROI_HALF,
                        y2_full=cy + CLICK_ROI_HALF,
                    )
                else:
                    fx0 = int(round(min(x0d, x) / state.scale))
                    fy0 = int(round((min(y0d, y) - INFO_PANEL_HEIGHT) / state.scale))
                    fx1 = int(round(max(x0d, x) / state.scale))
                    fy1 = int(round((max(y0d, y) - INFO_PANEL_HEIGHT) / state.scale))
                    fx0 = max(0, min(state.img_w - 1, fx0))
                    fy0 = max(0, min(state.img_h - 1, fy0))
                    fx1 = max(0, min(state.img_w - 1, fx1))
                    fy1 = max(0, min(state.img_h - 1, fy1))
                    if fx1 <= fx0 or fy1 <= fy0:
                        state.start_display = None
                        state.current_display = None
                        return
                    box = DrawnBox(x1_full=fx0, y1_full=fy0,
                                   x2_full=fx1, y2_full=fy1)

                if state.current_frame is not None:
                    box.mask = _auto_threshold_roi(
                        state.current_frame,
                        box.x1_full, box.y1_full,
                        box.x2_full, box.y2_full,
                    )
                    if box.mask is not None:
                        tx1, ty1, tx2, ty2, box.mask = _tighten_box_and_mask(
                            box.x1_full, box.y1_full,
                            box.x2_full, box.y2_full,
                            box.mask,
                        )
                        box.x1_full, box.y1_full = tx1, ty1
                        box.x2_full, box.y2_full = tx2, ty2

                state.committed_boxes.append(box)
                state.dirty = True
                state.start_display = None
                state.current_display = None
                state.needs_redraw = True

    return mouse_cb

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _draw_pending_boxes(
    bgr: np.ndarray,
    boxes: list[DrawnBox],
    scale: float,
    selected_idx: Optional[int],
) -> np.ndarray:
    """Draw committed pending boxes as magenta (or yellow if selected) outlines.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image.
    boxes : list of DrawnBox
        Pending boxes (full-resolution coordinates).
    scale : float
        Scale factor from full-res to display coordinates.
    selected_idx : int or None
        Index of the currently selected box (drawn in yellow).

    Returns
    -------
    np.ndarray
        Display image with pending box rectangles drawn.
    """
    out = bgr.copy()
    for i, b in enumerate(boxes):
        color = COLOR_SELECTED if i == selected_idx else COLOR_PENDING
        x1d, y1d = int(b.x1_full * scale), int(b.y1_full * scale)
        x2d, y2d = int(b.x2_full * scale), int(b.y2_full * scale)
        cv2.rectangle(out, (x1d, y1d), (x2d, y2d), color, 2)
        cv2.putText(out, f"L{i}", (x1d, max(y1d - 5, 10)),
                    FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)
    return out


def _draw_mask_overlays(
    bgr: np.ndarray,
    boxes: list[DrawnBox],
    scale: float,
    selected_idx: Optional[int],
) -> np.ndarray:
    """Overlay semi-transparent mask fills on pending boxes.

    Mask pixels are coloured purple; pixels inside the selected box's mask are
    coloured yellow to make editing feedback visible.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image.
    boxes : list of DrawnBox
        Pending boxes whose masks are to be drawn.
    scale : float
        Scale factor from full-res to display coordinates.
    selected_idx : int or None
        Index of the currently selected box (mask drawn in yellow).

    Returns
    -------
    np.ndarray
        Display image with mask overlays blended in.
    """
    overlay = bgr.copy()
    for i, b in enumerate(boxes):
        if b.mask is None:
            continue
        x1d = int(b.x1_full * scale)
        y1d = int(b.y1_full * scale)
        x2d = int(b.x2_full * scale)
        y2d = int(b.y2_full * scale)
        dw, dh = x2d - x1d, y2d - y1d
        if dw <= 0 or dh <= 0:
            continue
        mask_disp = cv2.resize(b.mask.astype(np.uint8),
                               (dw, dh), interpolation=cv2.INTER_NEAREST)
        color = COLOR_SELECTED if i == selected_idx else COLOR_MASK_FILL
        roi = overlay[y1d:y2d, x1d:x2d]
        roi[mask_disp == 1] = color
    return cv2.addWeighted(bgr, 0.5, overlay, 0.5, 0)


def _draw_drag_preview(
    bgr: np.ndarray,
    start: tuple[int, int],
    current: tuple[int, int],
) -> np.ndarray:
    """Draw a yellow in-progress drag rectangle.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image.
    start : tuple of (x, y)
        Mouse-down position in display coordinates.
    current : tuple of (x, y)
        Current mouse position in display coordinates.

    Returns
    -------
    np.ndarray
        Display image with drag preview drawn.
    """
    out = bgr.copy()
    x1 = min(start[0], current[0])
    y1 = min(start[1], current[1])
    x2 = max(start[0], current[0])
    y2 = max(start[1], current[1])
    cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_DRAG, 1)
    return out


def _draw_brush_cursor(
    bgr: np.ndarray,
    pos: tuple[int, int],
    radius_disp: int,
    is_erasing: bool,
) -> np.ndarray:
    """Draw a circle at the brush cursor position.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image.
    pos : tuple of (x, y)
        Cursor centre in display coordinates.
    radius_disp : int
        Brush radius in display pixels.
    is_erasing : bool
        When ``True`` draw in red (erase), otherwise green (paint).

    Returns
    -------
    np.ndarray
        Display image with cursor circle drawn.
    """
    out = bgr.copy()
    color = COLOR_BRUSH_ERASE if is_erasing else COLOR_BRUSH_ADD
    cv2.circle(out, pos, max(radius_disp, 1), color, 1, cv2.LINE_AA)
    return out


def render_add_frame(
    frame: np.ndarray,
    state: AppState,
    frame_idx: int,
    flagged_frames: list[int],
    frame_cursor: int,
    img_shape: tuple[int, int],
) -> np.ndarray:
    """Compose the full display canvas for the add-detections tool.

    Parameters
    ----------
    frame : np.ndarray
        Grayscale frame (uint8 or uint16) to display.
    state : AppState
        Current application state (pending boxes, brush state, etc.).
    frame_idx : int
        Current frame index.
    flagged_frames : list of int
        All flagged frame indices.
    frame_cursor : int
        Index of the current frame within *flagged_frames*.
    img_shape : tuple of (H, W)
        Original image dimensions.

    Returns
    -------
    np.ndarray
        Composed BGR canvas (info / image / keymap).
    """
    img_h, img_w = img_shape
    scale = state.scale

    gray     = _normalize_frame(frame)
    bgr_full = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    new_h    = max(1, int(round(img_h * scale)))
    new_w    = max(1, int(round(img_w * scale)))
    interp   = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
    bgr_scaled = cv2.resize(bgr_full, (new_w, new_h), interpolation=interp)

    # Mask overlays for pending boxes.
    if state.show_masks:
        bgr_scaled = _draw_mask_overlays(
            bgr_scaled, state.committed_boxes, scale, state.selected_box_idx
        )

    # Pending box outlines.
    bgr_scaled = _draw_pending_boxes(
        bgr_scaled, state.committed_boxes, scale, state.selected_box_idx
    )

    # Live drag preview (draw mode only).
    if (not state.brush_mode and state.is_dragging
            and state.start_display and state.current_display):
        bgr_scaled = _draw_drag_preview(
            bgr_scaled, state.start_display, state.current_display
        )

    # Brush cursor (brush mode only).
    if state.brush_mode and state.brush_display_pos is not None:
        radius_disp = max(1, int(round(state.brush_radius * scale)))
        bgr_scaled = _draw_brush_cursor(
            bgr_scaled, state.brush_display_pos, radius_disp,
            is_erasing=(state.brush_paint_value == 0),
        )

    width = bgr_scaled.shape[1]

    # Info panel.
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    if state.brush_mode:
        paint_label = "ERASE" if state.brush_paint_value == 0 else "PAINT"
        mode_tag = (
            f"  [BRUSH {paint_label} r={state.brush_radius}px"
            + (f" box={state.selected_box_idx}]" if state.selected_box_idx is not None
               else " — click to select]")
        )
    else:
        mode_tag = ""
    line1 = (
        f"Flagged {frame_cursor + 1}/{len(flagged_frames)}  "
        f"[Frame {frame_idx}]  |  Image: {img_w}x{img_h}{mode_tag}"
    )
    masks_tag = "ON" if state.show_masks else "OFF"
    line2 = (
        f"Pending: {len(state.committed_boxes)}"
        f"  |  Masks: {masks_tag}"
    )
    cv2.putText(panel, line1, (8, 17), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line2, (8, 38), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)

    keymap_panel = np.full((KEYMAP_HEIGHT, width, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(keymap_panel, KEYMAP_LABEL, (8, 20), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)

    return np.concatenate([panel, bgr_scaled, keymap_panel], axis=0)

# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def _load_larval_detections(
    frame_idx: int,
    data_dir: str,
) -> tuple[Optional[np.ndarray], Optional[list[np.ndarray]], Optional[np.ndarray]]:
    """Load existing larval annotation files for *frame_idx* if present.

    Masks are returned as a list of variable-size arrays (one per detection)
    rather than a stacked array, to support the per-instance encoding format
    used by this tool.

    Parameters
    ----------
    frame_idx : int
        Frame index.
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple of (boxes, masks_list, labels)
        ``boxes``      : float array ``[N, 4]`` or ``None``
        ``masks_list`` : list of uint8 arrays ``(H_i, W_i)`` or ``None``
        ``labels``     : uint8 array ``[N]`` or ``None``
    """
    rois_path   = path_larval_rois(frame_idx, data_dir)
    masks_path  = path_larval_masks(frame_idx, data_dir)
    labels_path = path_larval_labels(frame_idx, data_dir)

    boxes  = np.load(str(rois_path))   if rois_path.exists()   else None
    labels = np.load(str(labels_path)) if labels_path.exists() else None

    masks_list: Optional[list[np.ndarray]] = None
    if masks_path.exists():
        with open(str(masks_path), "r") as fh:
            payload = json.load(fh)
        rles = payload.get("masks", [])
        if rles:
            masks_list = decode_masks_list(rles)

    return boxes, masks_list, labels


def _boxes_from_saved(
    frame_idx: int,
    data_dir: str,
) -> list[DrawnBox]:
    """Load saved larval annotations for *frame_idx* as a list of DrawnBox objects.

    Parameters
    ----------
    frame_idx : int
        Frame index.
    data_dir : str
        Root data directory.

    Returns
    -------
    list of DrawnBox
        Previously saved boxes with their masks, or empty list if none exist.
    """
    boxes_arr, masks_list, labels = _load_larval_detections(frame_idx, data_dir)
    if boxes_arr is None:
        return []
    result = []
    for i, row in enumerate(boxes_arr):
        mask = masks_list[i] if (masks_list and i < len(masks_list)) else None
        lbl  = int(labels[i]) if labels is not None else 2
        result.append(DrawnBox(
            x1_full=int(row[0]), y1_full=int(row[1]),
            x2_full=int(row[2]), y2_full=int(row[3]),
            label=lbl, mask=mask,
        ))
    return result


def _save_frame(
    frame_idx: int,
    boxes: list[DrawnBox],
    data_dir: str,
    img_h: int,
    img_w: int,
) -> None:
    """Write *boxes* as the complete larval annotation set for *frame_idx*.

    Overwrites any existing files.  If *boxes* is empty the annotation files
    are removed so the frame is cleanly marked as having no detections.

    Parameters
    ----------
    frame_idx : int
        Frame index to write.
    boxes : list of DrawnBox
        All committed boxes for this frame (full-resolution coordinates).
    data_dir : str
        Root data directory.
    img_h : int
        Full-resolution image height (for clamping).
    img_w : int
        Full-resolution image width (for clamping).
    """
    if not boxes:
        for p in [
            path_larval_rois(frame_idx, data_dir),
            path_larval_masks(frame_idx, data_dir),
            path_larval_labels(frame_idx, data_dir),
        ]:
            if p.exists():
                p.unlink()
        print(f"  Cleared larval annotations for frame {frame_idx}")
        return

    boxes_arr = np.array(
        [[b.x1_full, b.y1_full, b.x2_full, b.y2_full] for b in boxes],
        dtype=np.int32,
    )
    boxes_arr[:, [0, 2]] = np.clip(boxes_arr[:, [0, 2]], 0, img_w - 1)
    boxes_arr[:, [1, 3]] = np.clip(boxes_arr[:, [1, 3]], 0, img_h - 1)
    labels_arr = np.array([b.label for b in boxes], dtype=np.uint8)

    masks_list: list[np.ndarray] = []
    for b, row in zip(boxes, boxes_arr):
        if b.mask is not None:
            masks_list.append(b.mask.astype(np.uint8))
        else:
            bh = int(row[3] - row[1])
            bw = int(row[2] - row[0])
            masks_list.append(np.ones((max(bh, 1), max(bw, 1)), dtype=np.uint8))

    np.save(str(path_larval_rois(frame_idx, data_dir)), boxes_arr)
    np.save(str(path_larval_labels(frame_idx, data_dir)), labels_arr)

    rles = encode_masks_list(masks_list)
    payload = {
        "boxes":  boxes_arr.tolist(),
        "labels": labels_arr.tolist(),
        "masks":  rles,
    }
    with open(str(path_larval_masks(frame_idx, data_dir)), "w") as fh:
        json.dump(payload, fh)

    print(f"  Saved {len(boxes)} larval annotations for frame {frame_idx} "
          f"→ {data_dir}/processing/larval/")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the interactive add-detections tool."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--data-dir", dest="data_dir", required=True,
                        help="Root data directory")
    parser.add_argument("--zoom", dest="zoom", type=float, default=2.0,
                        help="Display zoom factor relative to fit-to-screen (default: 2.0)")
    parser.add_argument("--sample", dest="sample", type=int, default=None,
                        help="Randomly sample N flagged frames. Omit to use all.")
    parser.add_argument("--seed", dest="seed", type=int, default=42,
                        help="Random seed for --sample (default: 42)")
    args = parser.parse_args()

    data_dir = args.data_dir

    # Load flagged frames.
    fp = path_flagged_frames(data_dir)
    if not fp.exists():
        print(f"No flagged_frames.json found at {fp}. "
              "Run viewer/flag_detections.py first.", file=sys.stderr)
        sys.exit(1)
    with open(str(fp), "r") as fh:
        flagged_frames: list[int] = sorted(json.load(fh))
    if not flagged_frames:
        print("flagged_frames.json is empty — nothing to annotate.")
        sys.exit(0)
    print(f"  {len(flagged_frames)} flagged frames loaded.")

    if args.sample is not None:
        if args.sample >= len(flagged_frames):
            print(f"  --sample {args.sample} >= {len(flagged_frames)} flagged frames; using all.")
        else:
            rng = np.random.default_rng(args.seed)
            flagged_frames = sorted(
                rng.choice(flagged_frames, size=args.sample, replace=False).tolist()
            )
            print(f"  Sampled {len(flagged_frames)} frames (seed={args.seed}).")

    print(f"Opening NDTiffGrid from {data_dir} ...")
    try:
        bf_path  = path_bf_pointer(data_dir)
        raw_grid = NDTiffGrid(bf_path)
    except Exception as exc:
        print(f"Error opening image data: {exc}", file=sys.stderr)
        sys.exit(1)

    reader = FrameReader(raw_grid)

    n_frames  = reader.n_frames
    img_shape = reader.img_shape  # (H, W)
    img_h, img_w = img_shape
    print(f"  n_frames={n_frames}  shape={img_shape}")

    base_scale = min(DISPLAY_MAX / img_h, DISPLAY_MAX / img_w)
    scale      = args.zoom * base_scale
    print(f"  Display scale: {scale:.3f}x (zoom={args.zoom}, base={base_scale:.3f})")

    frame_cursor = 0
    frame_idx    = flagged_frames[frame_cursor]

    state = AppState(scale=scale, img_h=img_h, img_w=img_w)
    state.current_frame  = reader.get_frame(frame_idx)
    state.committed_boxes = _boxes_from_saved(frame_idx, data_dir)
    if state.committed_boxes:
        print(f"  Loaded {len(state.committed_boxes)} saved annotations for frame {frame_idx}.")

    cv2.namedWindow("add_detections", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("add_detections", make_mouse_cb(state))

    while True:
        canvas = render_add_frame(
            state.current_frame, state,
            frame_idx, flagged_frames, frame_cursor,
            img_shape,
        )
        cv2.imshow("add_detections", canvas)
        state.needs_redraw = False

        key = cv2.waitKey(10) & 0xFF

        if state.needs_redraw:
            continue

        if key == 255:
            continue
        elif key in (KEY_QUIT, 27):
            if state.dirty:
                _save_frame(frame_idx, state.committed_boxes, data_dir, img_h, img_w)
            break
        elif key == KEY_TOGGLE_MASKS:
            state.show_masks = not state.show_masks
        elif key == KEY_BRUSH_MODE:
            state.brush_mode = not state.brush_mode
            if not state.brush_mode:
                state.selected_box_idx = None
                state.is_painting = False
        elif key == KEY_BRUSH_TOGGLE:
            state.brush_paint_value = 0 if state.brush_paint_value == 1 else 1
        elif key == KEY_BRUSH_BIGGER:
            state.brush_radius += BRUSH_RADIUS_STEP
        elif key == KEY_BRUSH_SMALLER:
            state.brush_radius = max(BRUSH_RADIUS_MIN,
                                     state.brush_radius - BRUSH_RADIUS_STEP)
        elif key == KEY_RETHRESHOLD:
            if (state.brush_mode and state.selected_box_idx is not None
                    and state.selected_box_idx < len(state.committed_boxes)
                    and state.current_frame is not None):
                box = state.committed_boxes[state.selected_box_idx]
                box.mask = _auto_threshold_roi(
                    state.current_frame,
                    box.x1_full, box.y1_full, box.x2_full, box.y2_full,
                )
                state.dirty = True
        elif key == KEY_CLEAR_MASK:
            if (state.brush_mode and state.selected_box_idx is not None
                    and state.selected_box_idx < len(state.committed_boxes)):
                box = state.committed_boxes[state.selected_box_idx]
                if box.mask is not None:
                    box.mask[:] = 0
                    state.dirty = True
        elif key == KEY_DELETE_BOX:
            if (state.brush_mode and state.selected_box_idx is not None
                    and state.selected_box_idx < len(state.committed_boxes)):
                state.committed_boxes.pop(state.selected_box_idx)
                state.selected_box_idx = None
                state.dirty = True
        elif key == KEY_UNDO:
            if not state.brush_mode and state.committed_boxes:
                state.committed_boxes.pop()
                state.dirty = True
                if (state.selected_box_idx is not None
                        and state.selected_box_idx >= len(state.committed_boxes)):
                    state.selected_box_idx = None
        elif key == KEY_SAVE:
            _save_frame(frame_idx, state.committed_boxes, data_dir, img_h, img_w)
            state.dirty = False
            state.selected_box_idx = None
        elif key == KEY_NEXT_FRAME:
            if state.dirty:
                _save_frame(frame_idx, state.committed_boxes, data_dir, img_h, img_w)
            if frame_cursor < len(flagged_frames) - 1:
                frame_cursor += 1
                frame_idx = flagged_frames[frame_cursor]
                state.current_frame   = reader.get_frame(frame_idx)
                state.committed_boxes = _boxes_from_saved(frame_idx, data_dir)
                state.selected_box_idx = None
                state.dirty = False
                if state.committed_boxes:
                    print(f"  Loaded {len(state.committed_boxes)} saved annotations "
                          f"for frame {frame_idx}.")
        elif key == KEY_PREV_FRAME:
            if state.dirty:
                _save_frame(frame_idx, state.committed_boxes, data_dir, img_h, img_w)
            if frame_cursor > 0:
                frame_cursor -= 1
                frame_idx = flagged_frames[frame_cursor]
                state.current_frame   = reader.get_frame(frame_idx)
                state.committed_boxes = _boxes_from_saved(frame_idx, data_dir)
                state.selected_box_idx = None
                state.dirty = False
                if state.committed_boxes:
                    print(f"  Loaded {len(state.committed_boxes)} saved annotations "
                          f"for frame {frame_idx}.")
        elif key in (KEY_NEXT_100, KEY_NEXT_100_ALT):
            if state.dirty:
                _save_frame(frame_idx, state.committed_boxes, data_dir, img_h, img_w)
            frame_cursor = min(frame_cursor + 100, len(flagged_frames) - 1)
            frame_idx = flagged_frames[frame_cursor]
            state.current_frame   = reader.get_frame(frame_idx)
            state.committed_boxes = _boxes_from_saved(frame_idx, data_dir)
            state.selected_box_idx = None
            state.dirty = False
            if state.committed_boxes:
                print(f"  Loaded {len(state.committed_boxes)} saved annotations "
                      f"for frame {frame_idx}.")
        elif key in (KEY_PREV_100, KEY_PREV_100_ALT):
            if state.dirty:
                _save_frame(frame_idx, state.committed_boxes, data_dir, img_h, img_w)
            frame_cursor = max(frame_cursor - 100, 0)
            frame_idx = flagged_frames[frame_cursor]
            state.current_frame   = reader.get_frame(frame_idx)
            state.committed_boxes = _boxes_from_saved(frame_idx, data_dir)
            state.selected_box_idx = None
            state.dirty = False
            if state.committed_boxes:
                print(f"  Loaded {len(state.committed_boxes)} saved annotations "
                      f"for frame {frame_idx}.")

    reader.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
