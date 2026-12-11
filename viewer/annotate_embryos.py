#!/usr/bin/env python3
"""
Interactive tool for annotating embryo positions to build embryo detector training data.

**Adding an ROI (draw mode — default):**
- *Click* to place a fixed-size ROI centred on the click point.
- *Click-drag* to draw an arbitrary bounding box.
- An Otsu threshold mask is computed automatically on commit.

A new ROI is always back-filled to frame 0 (the mask is computed from the
frame it is drawn on), so you can step forward to a frame where an embryo is
cleanly visible and click it there; it applies to every frame from the start.
To replace an existing box, delete the old one at frame 0 (``d``) first.

**Other keys:**
- ``t`` — toggle mask overlays.
- ``d`` — toggle delete mode (click near a box to remove it from that frame onward).
- ``h`` — toggle hatch mode (click near a box to mark ``hatching_at_frame``).
- ``s`` — save.
- ``q`` / Esc — quit (autosaves if dirty).

On save ('s'), all active ROIs per frame are written to::

    <data_dir>/processing/embryo/rois/rois_{:04d}.npy
    <data_dir>/processing/embryo/masks/masks_{:04d}.json
    <data_dir>/processing/embryo/labels/labels_{:04d}.npy

These are **separate** from the combined tracking pipeline files and form the
training dataset for the dedicated embryo detector.

Saving also rewrites ``<data_dir>/processing/embryo/rois_fixed.npy`` with the
boxes of the ROIs active at frame 0, so ``validate_once``, the hatch
classifier and the aggregation step all see the corrections.  The original
``detect_once`` output is kept once as ``rois_detected.npy``.  Rows of
``rois_fixed.npy`` match the ``roi_id`` values in ``hatch_frames.json``.

Boxes are labelled ``A<n>`` with ``n`` = that row number.  Deleting a box at
frame 0 renumbers the later embryos; deleting at any later frame does not.

Usage:
    python viewer/annotate_embryos.py -d <data_dir> [--roi-size 40] [--zoom 1.5]
"""

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import (
    path_bf_pointer,
    path_embryo_hatch_frames,
    path_embryo_labels,
    path_embryo_masks,
    path_embryo_rois,
    path_embryo_rois_fixed,
)
from tracking.detection import encode_masks_list, tighten_boxes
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

KEY_QUIT         = ord("q")
KEY_PREV_FRAME   = ord("j")
KEY_NEXT_FRAME   = ord("k")
KEY_PREV_100     = ord("J")
KEY_NEXT_100     = ord("K")
KEY_PREV_100_ALT = ord(",")  # Shift is not reported by the Qt backend
KEY_NEXT_100_ALT = ord(".")
KEY_TOGGLE_MASKS = ord("t")
KEY_TOGGLE_ROIS  = ord("r")
KEY_DELETE_MODE  = ord("d")
KEY_HATCH_MODE   = ord("h")
KEY_SAVE         = ord("s")

DRAG_THRESHOLD = 8   # display px; below this a drag is treated as a click

KEYMAP_LABEL = (
    "j/k: prev/next  ,/.: -/+100  r: rois  t: masks  d: delete  h: hatch mode  s: save  q: quit"
)

# Cyan colour for unhatched ROI rectangles (BGR).
COLOR_MANUAL    = (255, 255, 0)
# Orange colour for hatching ROI rectangles (BGR).
COLOR_HATCH     = (0, 165, 255)
# Red colour for delete-mode indicator.
COLOR_DELETE    = (0, 0, 220)
# Purple for mask fill overlays.
COLOR_MASK_FILL = (200, 80, 255)
# Yellow for live drag preview.
COLOR_DRAG      = (0, 255, 255)
# Radius within which a click is matched to an existing ROI (full-res pixels).
DELETE_RADIUS = 60

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EmbryoROI:
    """A manually annotated embryo ROI defined at a given frame.

    Attributes
    ----------
    x1_full, y1_full, x2_full, y2_full : int
        Bounding box corners in full-resolution image coordinates.
    created_at_frame : int
        Frame index at which this ROI was first placed.
    deleted_at_frame : int or None
        Frame index from which this ROI is removed (inclusive), or ``None`` if
        the ROI persists to the end of the sequence.
    hatching_at_frame : int or None
        Frame index at which this embryo transitions to the hatching state
        (head emerging), or ``None`` if not yet observed.  Frames at or after
        this index are written with label 2 (hatching); earlier frames with
        label 1 (unhatched).
    mask : np.ndarray or None
        Binary uint8 mask of shape ``(box_h, box_w)`` computed at creation
        time via Otsu thresholding.
    """
    x1_full: int
    y1_full: int
    x2_full: int
    y2_full: int
    created_at_frame: int
    deleted_at_frame: Optional[int] = None
    hatching_at_frame: Optional[int] = None
    mask: Optional[np.ndarray] = None

    @property
    def cx_full(self) -> int:
        """Centre x in full-resolution coordinates."""
        return (self.x1_full + self.x2_full) // 2

    @property
    def cy_full(self) -> int:
        """Centre y in full-resolution coordinates."""
        return (self.y1_full + self.y2_full) // 2


@dataclass
class AnnotationState:
    """Mutable state shared between the mouse callback and the main loop.

    Attributes
    ----------
    rois : list of EmbryoROI
        All ROIs created this session.
    delete_mode : bool
        When ``True``, clicks delete the nearest ROI instead of adding one.
    hatch_mode : bool
        When ``True``, clicks mark the nearest ROI's ``hatching_at_frame``
        at the current frame (click again to clear).
    frame_idx : int
        Current frame index (updated by main loop before each render).
    dirty : bool
        ``True`` if there are unsaved changes.
    needs_redraw : bool
        Set by mouse callback to request a canvas refresh without waiting for
        a key press.
    is_dragging : bool
        ``True`` while left button is held in draw mode.
    start_display : tuple or None
        Display-coordinate ``(x, y)`` of the mouse-down event.
    current_display : tuple or None
        Display-coordinate ``(x, y)`` of the last mouse position during drag.
    show_masks : bool
        Whether to draw mask overlays on annotated ROIs.
    scale : float
        Display scale factor (set from ``--zoom`` in main).
    img_h : int
        Full-resolution image height.
    img_w : int
        Full-resolution image width.
    current_frame : np.ndarray or None
        Most recent raw frame; used for auto-thresholding on ROI commit.
    """
    rois: list = field(default_factory=list)
    delete_mode: bool = False
    hatch_mode: bool = False
    frame_idx: int = 0
    dirty: bool = False
    needs_redraw: bool = False
    is_dragging: bool = False
    start_display: Optional[tuple[int, int]] = None
    current_display: Optional[tuple[int, int]] = None
    show_rois: bool = True
    show_masks: bool = True
    scale: float = 1.0
    img_h: int = 2048
    img_w: int = 2048
    current_frame: Optional[np.ndarray] = None

# ---------------------------------------------------------------------------
# ROI helpers
# ---------------------------------------------------------------------------

def active_rois(annotations: list[EmbryoROI], frame: int) -> list[EmbryoROI]:
    """Return ROIs that are visible at *frame*.

    Parameters
    ----------
    annotations : list of EmbryoROI
        All annotation objects.
    frame : int
        Current frame index.

    Returns
    -------
    list of EmbryoROI
        ROIs with ``created_at_frame <= frame`` and either no
        ``deleted_at_frame`` or ``deleted_at_frame > frame``.
    """
    return [
        r for r in annotations
        if r.created_at_frame <= frame
        and (r.deleted_at_frame is None or r.deleted_at_frame > frame)
    ]


def _roi_to_box(roi: EmbryoROI, img_h: int, img_w: int) -> np.ndarray:
    """Return the ROI as a clamped ``[x1, y1, x2, y2]`` box.

    Parameters
    ----------
    roi : EmbryoROI
        Source ROI.
    img_h : int
        Full-resolution image height (for clamping).
    img_w : int
        Full-resolution image width (for clamping).

    Returns
    -------
    np.ndarray
        Shape ``(4,)`` int32 array ``[x1, y1, x2, y2]``.
    """
    x1 = max(0, roi.x1_full)
    y1 = max(0, roi.y1_full)
    x2 = min(img_w, roi.x2_full)
    y2 = min(img_h, roi.y2_full)
    return np.array([x1, y1, x2, y2], dtype=np.int32)


def fixed_roi_list(annotations: list[EmbryoROI]) -> list[EmbryoROI]:
    """Return the ROIs that make up ``rois_fixed.npy`` (active at frame 0).

    Parameters
    ----------
    annotations : list of EmbryoROI
        All annotation objects.

    Returns
    -------
    list of EmbryoROI
        ROIs active at frame 0 in annotation order; deleted ROIs are excluded.
        The position in this list is the ROI's ``roi_id``.
    """
    return active_rois(annotations, 0)


def fixed_roi_boxes(
    annotations: list[EmbryoROI],
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """Return the ``rois_fixed.npy`` array for *annotations*.

    Parameters
    ----------
    annotations : list of EmbryoROI
        All annotation objects.
    img_h : int
        Full-resolution image height (for clamping).
    img_w : int
        Full-resolution image width (for clamping).

    Returns
    -------
    np.ndarray
        Shape ``(N, 4)`` int32 array of ``[x1, y1, x2, y2]`` boxes, one row per
        entry of :func:`fixed_roi_list`.
    """
    rois = fixed_roi_list(annotations)
    if not rois:
        return np.zeros((0, 4), dtype=np.int32)
    return np.stack([_roi_to_box(r, img_h, img_w) for r in rois]).astype(np.int32)


def roi_labels(
    annotations: list[EmbryoROI],
    rois: list[EmbryoROI],
) -> list[int]:
    """Return the display number of each ROI in *rois*.

    A ROI's number is its index in :func:`fixed_roi_list` (the row in
    ``rois_fixed.npy`` and the ``roi_id`` in ``hatch_frames.json``).  Deleting a
    ROI at frame 0 removes it from that list and renumbers the later embryos;
    deleting it at any later frame leaves all numbers unchanged.

    Parameters
    ----------
    annotations : list of EmbryoROI
        All annotation objects.
    rois : list of EmbryoROI
        ROIs to number (typically those active at the current frame).

    Returns
    -------
    list of int
        One number per entry of *rois*.  ROIs missing from the fixed list
        (not expected) are numbered after it.
    """
    index = {id(r): i for i, r in enumerate(fixed_roi_list(annotations))}
    extra = len(index)
    labels: list[int] = []
    for r in rois:
        if id(r) in index:
            labels.append(index[id(r)])
        else:
            labels.append(extra)
            extra += 1
    return labels


def _make_placeholder_mask(box_h: int, box_w: int) -> np.ndarray:
    """Return an all-ones uint8 mask of shape ``(box_h, box_w)``.

    Used as a fallback when no segmentation mask is available.

    Parameters
    ----------
    box_h : int
        Mask height in pixels.
    box_w : int
        Mask width in pixels.

    Returns
    -------
    np.ndarray
        uint8 array of ones with shape ``(box_h, box_w)``.
    """
    return np.ones((max(box_h, 1), max(box_w, 1)), dtype=np.uint8)


def _auto_threshold_roi(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> np.ndarray:
    """Return an Otsu-thresholded binary mask for the ROI defined by *x1..y2*.

    The crop is normalised to uint8 then an Otsu inverted threshold is applied
    (embryos are dark on a bright background, so dark pixels → foreground=1).
    Falls back to an all-ones mask when the crop is uniform or empty.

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
    h, w = max(y2 - y1, 1), max(x2 - x1, 1)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.ones((h, w), dtype=np.uint8)
    gray = _normalize_frame(crop)
    if int(gray.max()) == int(gray.min()):
        return np.ones_like(gray, dtype=np.uint8)
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask.astype(np.uint8)

def _load_rois_fixed(
    data_dir: str,
    frame0: np.ndarray,
    img_h: int,
    img_w: int,
) -> list[EmbryoROI]:
    """Load fixed embryo ROIs from ``detect_once`` output and seed annotations.

    Reads ``processing/embryo/rois_fixed.npy`` (written by
    ``l1_detection.py detect_once``) and converts each N×4 ``[x1,y1,x2,y2]``
    box into an :class:`EmbryoROI` with ``created_at_frame=0`` and an
    auto-computed Otsu mask.  Returns an empty list if the file does not exist.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    frame0 : np.ndarray
        Full-resolution frame 0 used for Otsu mask computation.
    img_h : int
        Full-resolution image height (for clamping).
    img_w : int
        Full-resolution image width (for clamping).

    Returns
    -------
    list of EmbryoROI
        One ROI per detected embryo, or empty list if file absent.
    """
    rois_path = path_embryo_rois_fixed(data_dir)
    if not rois_path.exists():
        return []

    # Restore previously saved hatching_at_frame values if present.
    hatch_path = path_embryo_hatch_frames(data_dir)
    saved_hatch: dict[int, int | None] = {}
    if hatch_path.exists():
        import json as _json
        with open(str(hatch_path)) as _fh:
            for entry in _json.load(_fh):
                saved_hatch[entry['roi_id']] = entry.get('hatching_at_frame')

    boxes = np.load(str(rois_path))
    rois: list[EmbryoROI] = []
    for box in boxes:
        x1, y1, x2, y2 = (
            int(max(0, box[0])), int(max(0, box[1])),
            int(min(img_w, box[2])), int(min(img_h, box[3])),
        )
        if x2 <= x1 or y2 <= y1:
            continue
        roi = EmbryoROI(
            x1_full=x1, y1_full=y1,
            x2_full=x2, y2_full=y2,
            created_at_frame=0,
        )
        roi.mask = _auto_threshold_roi(frame0, x1, y1, x2, y2)
        if roi.mask is not None and roi.mask.any():
            tight = tighten_boxes(
                np.array([[x1, y1, x2, y2]], dtype=np.int32),
                roi.mask[np.newaxis],
            )[0]
            tx1, ty1, tx2, ty2 = (int(tight[0]), int(tight[1]),
                                   int(tight[2]), int(tight[3]))
            rel_y0 = ty1 - y1
            rel_x0 = tx1 - x1
            roi.mask = roi.mask[rel_y0:rel_y0 + (ty2 - ty1),
                                 rel_x0:rel_x0 + (tx2 - tx1)]
            roi.x1_full, roi.y1_full = tx1, ty1
            roi.x2_full, roi.y2_full = tx2, ty2
        roi_id = len(rois)
        roi.hatching_at_frame = saved_hatch.get(roi_id)
        rois.append(roi)
    return rois


# ---------------------------------------------------------------------------
# Mouse callback
# ---------------------------------------------------------------------------

def _make_mouse_cb(
    state: AnnotationState,
    roi_half: int = 40,
) -> callable:
    """Return an OpenCV mouse callback that adds, deletes, or hatch-marks embryo ROIs.

    In **draw mode** (default), left-click places a ``(2*roi_half) × (2*roi_half)``
    box centred on the click; left-click-drag draws an arbitrary box.  An Otsu
    threshold mask is computed automatically on commit.

    In **delete mode** ('d'), clicking near a box removes it from the current frame
    onward.

    In **hatch mode** ('h'), clicking near a box marks its ``hatching_at_frame``;
    clicking the same frame again clears it.

    Parameters
    ----------
    state : AnnotationState
        Shared mutable state updated by the callback.
    roi_half : int
        Half-size of the click-placed bounding box in full-resolution pixels.

    Returns
    -------
    callable
        OpenCV mouse callback with signature ``(event, x, y, flags, param)``.
    """
    def mouse_cb(event: int, x: int, y: int, flags: int, param: object) -> None:
        if state.delete_mode or state.hatch_mode:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            y_in_frame = y - INFO_PANEL_HEIGHT
            if y_in_frame < 0:
                return
            img_x = int(round(x / state.scale))
            img_y = int(round(y_in_frame / state.scale))
            img_x = max(0, min(state.img_w - 1, img_x))
            img_y = max(0, min(state.img_h - 1, img_y))

            rois_now = active_rois(state.rois, state.frame_idx)
            if not rois_now:
                return
            dists = [
                ((r.cx_full - img_x) ** 2 + (r.cy_full - img_y) ** 2) ** 0.5
                for r in rois_now
            ]
            nearest_idx = int(np.argmin(dists))
            if dists[nearest_idx] > DELETE_RADIUS:
                return
            roi = rois_now[nearest_idx]
            if state.delete_mode:
                roi.deleted_at_frame = state.frame_idx
            else:
                # Toggle: clicking the same frame clears, otherwise sets.
                if roi.hatching_at_frame == state.frame_idx:
                    roi.hatching_at_frame = None
                else:
                    roi.hatching_at_frame = state.frame_idx
            state.dirty = True
            state.needs_redraw = True
            return

        # Draw mode: support click (fixed box) and click-drag (arbitrary box).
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
                # Click: place a fixed-size centred box.
                img_x = int(round(x / state.scale))
                img_y = int(round((y - INFO_PANEL_HEIGHT) / state.scale))
                img_x = max(roi_half, min(state.img_w - roi_half, img_x))
                img_y = max(roi_half, min(state.img_h - roi_half, img_y))
                roi = EmbryoROI(
                    x1_full=img_x - roi_half,
                    y1_full=img_y - roi_half,
                    x2_full=img_x + roi_half,
                    y2_full=img_y + roi_half,
                    created_at_frame=0,
                )
            else:
                # Drag: use the drawn rectangle.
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
                roi = EmbryoROI(
                    x1_full=fx0, y1_full=fy0,
                    x2_full=fx1, y2_full=fy1,
                    created_at_frame=0,
                )

            if state.current_frame is not None:
                roi.mask = _auto_threshold_roi(
                    state.current_frame,
                    roi.x1_full, roi.y1_full,
                    roi.x2_full, roi.y2_full,
                )
                if roi.mask is not None and roi.mask.any():
                    tight = tighten_boxes(
                        np.array([[roi.x1_full, roi.y1_full,
                                   roi.x2_full, roi.y2_full]], dtype=np.int32),
                        roi.mask[np.newaxis],
                    )[0]
                    tx1, ty1, tx2, ty2 = (int(tight[0]), int(tight[1]),
                                          int(tight[2]), int(tight[3]))
                    rel_y0 = ty1 - roi.y1_full
                    rel_x0 = tx1 - roi.x1_full
                    roi.mask = roi.mask[rel_y0:rel_y0 + (ty2 - ty1),
                                        rel_x0:rel_x0 + (tx2 - tx1)]
                    roi.x1_full, roi.y1_full = tx1, ty1
                    roi.x2_full, roi.y2_full = tx2, ty2

            state.rois.append(roi)
            state.dirty = True
            state.start_display = None
            state.current_display = None
            state.needs_redraw = True

    return mouse_cb

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _draw_manual_rois(
    bgr: np.ndarray,
    rois: list[EmbryoROI],
    scale: float,
    img_h: int,
    img_w: int,
    delete_mode: bool,
    frame_idx: int,
    show_rois: bool = True,
    show_masks: bool = True,
    roi_ids: Optional[list[int]] = None,
) -> np.ndarray:
    """Overlay colour-coded rectangles (and optional mask fills) for annotated ROIs.

    Unhatched ROIs are drawn in cyan; ROIs at or past their ``hatching_at_frame``
    are drawn in orange.  In delete mode all boxes are drawn in red.
    Mask fills are blended in purple before the outlines are drawn.
    When *show_rois* is ``False`` the entire overlay is skipped.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image (already scaled for display).
    rois : list of EmbryoROI
        Active ROIs for the current frame.
    scale : float
        Scale factor from full-res to display coordinates.
    img_h : int
        Full-resolution image height (used for box clamping).
    img_w : int
        Full-resolution image width (used for box clamping).
    delete_mode : bool
        When ``True``, draw all boxes in red to indicate delete mode is active.
    frame_idx : int
        Current frame index, used to determine each ROI's hatching state.
    show_rois : bool
        When ``False``, skip all ROI overlays (boxes and masks).
    show_masks : bool
        When ``True``, draw semi-transparent mask fills before the outlines.
    roi_ids : list of int or None
        Number shown on each box (see :func:`roi_labels`); defaults to the
        position in *rois*.

    Returns
    -------
    np.ndarray
        Display image with manual ROI overlays drawn.
    """
    if not show_rois:
        return bgr

    # --- Mask fill pass ---
    if show_masks:
        overlay = bgr.copy()
        for roi in rois:
            if roi.mask is None:
                continue
            box = _roi_to_box(roi, img_h, img_w)
            x1d = int(box[0] * scale)
            y1d = int(box[1] * scale)
            x2d = int(box[2] * scale)
            y2d = int(box[3] * scale)
            dw, dh = x2d - x1d, y2d - y1d
            if dw <= 0 or dh <= 0:
                continue
            mask_disp = cv2.resize(roi.mask.astype(np.uint8), (dw, dh),
                                   interpolation=cv2.INTER_NEAREST)
            roi_region = overlay[y1d:y2d, x1d:x2d]
            roi_region[mask_disp == 1] = COLOR_MASK_FILL
        bgr = cv2.addWeighted(bgr, 0.5, overlay, 0.5, 0)

    # --- Box outline pass ---
    out = bgr.copy()
    for i, roi in enumerate(rois):
        if delete_mode:
            color = COLOR_DELETE
        elif roi.hatching_at_frame is not None and frame_idx >= roi.hatching_at_frame:
            color = COLOR_HATCH
        else:
            color = COLOR_MANUAL
        box = _roi_to_box(roi, img_h, img_w)
        x1d, y1d, x2d, y2d = (box * scale).astype(int)
        cv2.rectangle(out, (x1d, y1d), (x2d, y2d), color, 2)
        cv2.putText(
            out, f"A{roi_ids[i] if roi_ids is not None else i}", (x1d, max(y1d - 5, 10)),
            FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA,
        )
    return out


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
    y1 = min(start[1] - INFO_PANEL_HEIGHT, current[1] - INFO_PANEL_HEIGHT)
    x2 = max(start[0], current[0])
    y2 = max(start[1] - INFO_PANEL_HEIGHT, current[1] - INFO_PANEL_HEIGHT)
    cv2.rectangle(out, (x1, max(y1, 0)), (x2, max(y2, 0)), COLOR_DRAG, 1)
    return out


def render_annotate_frame(
    frame: np.ndarray,
    scale: float,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    manual_rois: list[EmbryoROI],
    delete_mode: bool,
    hatch_mode: bool,
    dirty: bool,
    show_rois: bool = True,
    show_masks: bool = True,
    drag_start: Optional[tuple[int, int]] = None,
    drag_current: Optional[tuple[int, int]] = None,
    roi_ids: Optional[list[int]] = None,
) -> np.ndarray:
    """Compose the full display canvas with manual ROI overlays.

    Parameters
    ----------
    frame : np.ndarray
        Grayscale frame (uint8 or uint16).
    scale : float
        Display scale factor.
    frame_idx : int
        Current frame index.
    n_frames : int
        Total frame count.
    img_shape : tuple of (H, W)
        Original image dimensions.
    manual_rois : list of EmbryoROI
        Active manually annotated ROIs for this frame.
    delete_mode : bool
        Whether delete mode is active.
    hatch_mode : bool
        Whether hatch mode is active.
    dirty : bool
        Whether there are unsaved changes (shown in info panel).
    show_rois : bool
        Whether to draw ROI boxes and mask fills.
    show_masks : bool
        Whether to draw semi-transparent mask fills (only when *show_rois* is True).
    drag_start : tuple or None
        Mouse-down display position for live drag preview.
    drag_current : tuple or None
        Current mouse display position for live drag preview.
    roi_ids : list of int or None
        Number shown on each box (see :func:`roi_labels`).

    Returns
    -------
    np.ndarray
        Composed BGR canvas.
    """
    img_h, img_w = img_shape

    gray     = _normalize_frame(frame)
    bgr_full = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w     = bgr_full.shape[:2]
    interp   = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    bgr_scaled = cv2.resize(bgr_full, (int(w * scale), int(h * scale)),
                            interpolation=interp)

    bgr_scaled = _draw_manual_rois(
        bgr_scaled, manual_rois, scale, img_h, img_w,
        delete_mode, frame_idx, show_rois=show_rois, show_masks=show_masks,
        roi_ids=roi_ids,
    )

    if drag_start is not None and drag_current is not None:
        bgr_scaled = _draw_drag_preview(bgr_scaled, drag_start, drag_current)

    width  = bgr_scaled.shape[1]

    # Info panel.
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    if delete_mode:
        mode_tag = "  [DELETE MODE]"
    elif hatch_mode:
        mode_tag = "  [HATCH MODE]"
    else:
        mode_tag = ""
    dirty_tag = "  *" if dirty else ""
    line1 = f"Frame: {frame_idx}/{n_frames - 1}  |  Image: {img_w}x{img_h}{mode_tag}{dirty_tag}"
    rois_tag  = "ON" if show_rois  else "OFF"
    masks_tag = "ON" if show_masks else "OFF"
    line2 = f"Manual ROIs: {len(manual_rois)}  |  ROIs: {rois_tag}  |  Masks: {masks_tag}"
    if delete_mode:
        line1_color = COLOR_DELETE
    elif hatch_mode:
        line1_color = COLOR_HATCH
    else:
        line1_color = COLOR_TEXT
    cv2.putText(
        panel, line1, (8, 17), FONT, FONT_SCALE,
        line1_color, FONT_THICKNESS, cv2.LINE_AA,
    )
    cv2.putText(
        panel, line2, (8, 38), FONT, FONT_SCALE,
        COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA,
    )

    keymap_panel = np.full((KEYMAP_HEIGHT, width, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(keymap_panel, KEYMAP_LABEL, (8, 20), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)

    return np.concatenate([panel, bgr_scaled, keymap_panel], axis=0)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def _save_all_frames(
    annotations: list[EmbryoROI],
    data_dir: str,
    img_h: int,
    img_w: int,
    max_frame: int,
) -> None:
    """Write embryo annotations to ``processing/embryo/`` for each relevant frame.

    Only frames in the range ``[min(created_at_frame), max_frame]`` are written.
    For each such frame the active ROIs are converted to bounding boxes and masks
    (Otsu-computed when available, all-ones placeholder otherwise) and saved in
    the JSON+npy format used by the detection pipeline.

    Existing embryo annotation files for a given frame are **overwritten** (the
    full active set for that frame is authoritative).

    Also rewrites ``rois_fixed.npy`` (boxes active at frame 0), backing up the
    original ``detect_once`` output to ``rois_detected.npy`` the first time.

    Parameters
    ----------
    annotations : list of EmbryoROI
        All annotation objects created this session.
    data_dir : str
        Root data directory.
    img_h : int
        Full-resolution image height.
    img_w : int
        Full-resolution image width.
    max_frame : int
        Last frame index to write (inclusive).
    """
    if not annotations:
        print("  No annotations to save.")
        return

    first_frame = min(r.created_at_frame for r in annotations)
    n_written = 0

    for idx in range(first_frame, max_frame + 1):
        rois_now = active_rois(annotations, idx)
        if not rois_now:
            continue

        boxes_list = [_roi_to_box(r, img_h, img_w) for r in rois_now]
        boxes_arr  = np.stack(boxes_list, axis=0).astype(np.int32)  # [N, 4]
        # Label 1 = unhatched, 2 = hatching (head emerging).
        labels_arr = np.array(
            [
                2 if (r.hatching_at_frame is not None and idx >= r.hatching_at_frame)
                else 1
                for r in rois_now
            ],
            dtype=np.uint8,
        )

        masks_list = []
        for r, box in zip(rois_now, boxes_arr):
            bh = int(box[3] - box[1])
            bw = int(box[2] - box[0])
            if r.mask is not None and r.mask.shape == (bh, bw):
                masks_list.append(r.mask.astype(np.uint8))
            else:
                masks_list.append(_make_placeholder_mask(bh, bw))

        np.save(str(path_embryo_rois(idx, data_dir)), boxes_arr)
        np.save(str(path_embryo_labels(idx, data_dir)), labels_arr)

        rles = encode_masks_list(masks_list)
        payload = {
            "boxes":  boxes_arr.tolist(),
            "labels": labels_arr.tolist(),
            "masks":  rles,
        }
        with open(str(path_embryo_masks(idx, data_dir)), "w") as fh:
            json.dump(payload, fh)

        n_written += 1

    print(f"  Saved embryo annotations for {n_written} frames "
          f"(frames {first_frame}–{max_frame}) → {data_dir}/processing/embryo/")

    # Rewrite rois_fixed.npy so downstream steps see the corrections; keep the
    # original detector output once as rois_detected.npy.
    p_fixed = path_embryo_rois_fixed(data_dir)
    p_detected = p_fixed.with_name("rois_detected.npy")
    if p_fixed.exists() and not p_detected.exists():
        shutil.copy2(str(p_fixed), str(p_detected))
        print(f"  Backed up original detections → {p_detected}")
    fixed_boxes = fixed_roi_boxes(annotations, img_h, img_w)
    np.save(str(p_fixed), fixed_boxes)
    print(f"  Wrote {len(fixed_boxes)} corrected boxes → {p_fixed}")

    # Write hatch-frame summary: roi_id is the row index in rois_fixed.npy.
    fixed_rois = fixed_roi_list(annotations)
    hatch_summary = [
        {
            "roi_id":           i,
            "cx":               r.cx_full,
            "cy":               r.cy_full,
            "created_at_frame": r.created_at_frame,
            "hatching_at_frame": r.hatching_at_frame,
        }
        for i, r in enumerate(fixed_rois)
    ]
    p_hatch = path_embryo_hatch_frames(data_dir)
    with open(str(p_hatch), "w") as fh:
        json.dump(hatch_summary, fh, indent=2)
    n_hatched = sum(1 for r in fixed_rois if r.hatching_at_frame is not None)
    print(f"  Saved hatch-frame summary ({n_hatched}/{len(fixed_rois)} hatched) → {p_hatch}")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the interactive embryo annotation tool."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--data-dir", dest="data_dir", required=True,
                        help="Root data directory")
    parser.add_argument("--roi-size", dest="roi_size", type=int, default=40,
                        help="ROI side length in pixels for click-placed boxes (default: 40)")
    parser.add_argument("--zoom", dest="zoom", type=float, default=1.5,
                        help="Display zoom factor relative to fit-to-screen (default: 1.5)")
    args = parser.parse_args()

    data_dir = args.data_dir
    roi_half = args.roi_size // 2

    print(f"Opening NDTiffGrid from {data_dir} ...")
    try:
        bf_path  = path_bf_pointer(data_dir)
        raw_grid = NDTiffGrid(bf_path)
    except Exception as exc:
        print(f"Error opening image data: {exc}", file=sys.stderr)
        sys.exit(1)

    reader = FrameReader(raw_grid)

    n_frames  = reader.n_frames
    img_shape = reader.img_shape   # (H, W)
    img_h, img_w = img_shape
    print(f"  n_frames={n_frames}  shape={img_shape}")

    base_scale = min(DISPLAY_MAX / img_h, DISPLAY_MAX / img_w, 1.0)
    scale      = base_scale * args.zoom
    print(f"  Display scale: {scale:.3f}x (zoom={args.zoom}, base={base_scale:.3f})")

    frame_idx = 0
    state = AnnotationState(scale=scale, img_h=img_h, img_w=img_w)
    state.current_frame = reader.get_frame(frame_idx)

    preloaded = _load_rois_fixed(data_dir, state.current_frame, img_h, img_w)
    if preloaded:
        state.rois = preloaded
        state.dirty = True
        print(f"  Loaded {len(preloaded)} fixed embryo ROIs from rois_fixed.npy")
    else:
        print("  No rois_fixed.npy found — starting with empty annotations.")

    cv2.namedWindow("annotate_embryos", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("annotate_embryos", _make_mouse_cb(state, roi_half=roi_half))

    while True:
        state.frame_idx = frame_idx
        rois_now = active_rois(state.rois, frame_idx)

        canvas = render_annotate_frame(
            state.current_frame,
            scale, frame_idx, n_frames, img_shape,
            rois_now, state.delete_mode, state.hatch_mode, state.dirty,
            show_rois=state.show_rois,
            show_masks=state.show_masks,
            drag_start=state.start_display,
            drag_current=state.current_display,
            roi_ids=roi_labels(state.rois, rois_now),
        )
        cv2.imshow("annotate_embryos", canvas)
        state.needs_redraw = False

        key = cv2.waitKey(30) & 0xFF

        if state.needs_redraw:
            continue

        if key == 255:
            continue
        elif key in (KEY_QUIT, 27):  # q or Esc
            if state.dirty:
                print("  Unsaved annotations — saving before exit ...")
                _save_all_frames(state.rois, data_dir, img_h, img_w, frame_idx)
            break
        elif key == KEY_TOGGLE_ROIS:
            state.show_rois = not state.show_rois
        elif key == KEY_TOGGLE_MASKS:
            state.show_masks = not state.show_masks
        elif key == KEY_NEXT_FRAME:
            frame_idx = min(frame_idx + 1, n_frames - 1)
            state.current_frame = reader.get_frame(frame_idx)
        elif key == KEY_PREV_FRAME:
            frame_idx = max(frame_idx - 1, 0)
            state.current_frame = reader.get_frame(frame_idx)
        elif key in (KEY_NEXT_100, KEY_NEXT_100_ALT):
            frame_idx = min(frame_idx + 100, n_frames - 1)
            state.current_frame = reader.get_frame(frame_idx)
        elif key in (KEY_PREV_100, KEY_PREV_100_ALT):
            frame_idx = max(frame_idx - 100, 0)
            state.current_frame = reader.get_frame(frame_idx)
        elif key == KEY_DELETE_MODE:
            state.delete_mode = not state.delete_mode
            if state.delete_mode:
                state.hatch_mode = False
        elif key == KEY_HATCH_MODE:
            state.hatch_mode = not state.hatch_mode
            if state.hatch_mode:
                state.delete_mode = False
        elif key == KEY_SAVE:
            _save_all_frames(state.rois, data_dir, img_h, img_w, frame_idx)
            state.dirty = False

    reader.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
