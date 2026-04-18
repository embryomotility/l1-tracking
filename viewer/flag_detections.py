#!/usr/bin/env python3
"""
Interactive viewer for flagging frames that have missing larval detections.

Based on viewer/tracks.py.  Navigate with j/k; press 'f' to toggle a flag on
the current frame.  Flagged frames are highlighted with a red border and a
"[FLAGGED]" tag in the info panel.  Press 's' to save the flagged frame list
to ``<data_dir>/processing/flagged_frames.json``.  The file is also saved
automatically on quit if there are unsaved changes.

Usage:
    python viewer/flag_detections.py -d <data_dir> [--background /path/to/bg.npy]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Allow running from the repo root without an install step.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_bf_pointer, path_flagged_frames
from viewer.tracks import (
    FrameReader,
    _compute_background,
    _load_detections,
    _make_info_panel,
    _make_keymap_panel,
    _normalize_frame,
    _scale_to_fit,
    _draw_detections,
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

KEY_QUIT        = ord("q")
KEY_TOGGLE_ROIS = ord("r")
KEY_PREV_FRAME  = ord("j")
KEY_NEXT_FRAME  = ord("k")
KEY_TOGGLE_BG   = ord("b")
KEY_FLAG        = ord("f")
KEY_SAVE        = ord("s")

KEYMAP_LABEL = "j/k: prev/next  r: ROIs  b: bg-sub  f: flag/unflag  s: save  q: quit"

COLOR_FLAGGED   = (0, 0, 220)    # red (BGR) for flagged border / text
BORDER_THICKNESS = 4

# ---------------------------------------------------------------------------
# Detection filtering
# ---------------------------------------------------------------------------

LARVA_LABEL = 2


def _filter_larvae(
    boxes: Optional[np.ndarray],
    masks: Optional[np.ndarray],
    labels: Optional[np.ndarray],
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Return only larval detections (label == 2) from a detection triple.

    Parameters
    ----------
    boxes : np.ndarray or None
        Bounding boxes ``[N, 4]``.
    masks : np.ndarray or None
        Segmentation masks ``[N, H, W]``.
    labels : np.ndarray or None
        Class labels ``[N]``.

    Returns
    -------
    tuple of (boxes, masks, labels)
        Filtered arrays containing only larvae, or the original values when
        *labels* is ``None``.
    """
    if labels is None or boxes is None:
        return boxes, masks, labels
    idx = np.where(labels == LARVA_LABEL)[0]
    f_boxes  = boxes[idx]
    f_labels = labels[idx]
    f_masks  = masks[idx] if masks is not None else None
    return f_boxes, f_masks, f_labels


# ---------------------------------------------------------------------------
# Flagged frames I/O
# ---------------------------------------------------------------------------

def _load_flagged(data_dir: str) -> set[int]:
    """Load flagged frame indices from ``flagged_frames.json`` if it exists.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    set of int
        Previously flagged frame indices, or empty set if the file is absent.
    """
    p = path_flagged_frames(data_dir)
    if not p.exists():
        return set()
    with open(str(p), "r") as fh:
        return set(json.load(fh))


def _save_flagged(flagged: set[int], data_dir: str) -> None:
    """Write the sorted list of flagged frame indices to ``flagged_frames.json``.

    Parameters
    ----------
    flagged : set of int
        Frame indices to persist.
    data_dir : str
        Root data directory.
    """
    p = path_flagged_frames(data_dir)
    with open(str(p), "w") as fh:
        json.dump(sorted(flagged), fh)
    print(f"  Saved {len(flagged)} flagged frames → {p}")

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_flag_frame(
    frame: np.ndarray,
    scale: float,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    boxes: Optional[np.ndarray],
    masks: Optional[np.ndarray],
    labels: Optional[np.ndarray],
    show_bg: bool,
    is_flagged: bool,
    n_flagged: int,
) -> np.ndarray:
    """Compose the full display canvas, adding flagged-frame indicators.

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
    show_rois : bool
        Whether to draw detection overlays.
    boxes : np.ndarray or None
        Bounding boxes for this frame.
    masks : np.ndarray or None
        Segmentation masks for this frame.
    labels : np.ndarray or None
        Class labels for this frame.
    show_bg : bool
        Whether *frame* is the background-subtracted detector input.
    is_flagged : bool
        Whether the current frame is flagged.
    n_flagged : int
        Total number of flagged frames.

    Returns
    -------
    np.ndarray
        Composed BGR canvas (info panel / image / keymap).
    """
    gray          = _normalize_frame(frame)
    bgr_full      = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    bgr_scaled, _ = _scale_to_fit(bgr_full, DISPLAY_MAX)

    if show_rois and boxes is not None and len(boxes) > 0:
        frame_panel = _draw_detections(bgr_scaled, boxes, masks, labels, scale)
    else:
        frame_panel = bgr_scaled

    # Draw a red border around the frame panel when flagged.
    if is_flagged:
        h_fp, w_fp = frame_panel.shape[:2]
        cv2.rectangle(
            frame_panel,
            (0, 0),
            (w_fp - 1, h_fp - 1),
            COLOR_FLAGGED,
            BORDER_THICKNESS,
        )

    width = frame_panel.shape[1]
    n_dets = len(boxes) if boxes is not None else None

    # Build info panel with extra flagged-state line.
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    h_img, w_img = img_shape
    bg_tag  = "  [BG-SUB]" if show_bg else ""
    flag_tag = "  [FLAGGED]" if is_flagged else ""
    line1 = f"Frame: {frame_idx}/{n_frames - 1}  |  Image: {w_img}x{h_img}{bg_tag}{flag_tag}"
    line2 = (
        f"Detections: {'ON' if show_rois else 'OFF'}"
        + (f"  ({n_dets} found)" if n_dets is not None else "")
        + f"  |  Flagged: {n_flagged}"
    )
    cv2.putText(
        panel, line1, (8, 17), FONT, FONT_SCALE,
        COLOR_FLAGGED if is_flagged else ((0, 200, 255) if show_bg else COLOR_TEXT),
        FONT_THICKNESS, cv2.LINE_AA,
    )
    cv2.putText(
        panel, line2, (8, 38), FONT, FONT_SCALE,
        (0, 220, 0) if show_rois else COLOR_TEXT,
        FONT_THICKNESS, cv2.LINE_AA,
    )

    keymap_panel = _make_keymap_panel(width)
    # Override keymap text with flag-tool bindings.
    keymap_panel[:] = 0
    keymap_panel[:] = (20, 20, 20)
    cv2.putText(keymap_panel, KEYMAP_LABEL, (8, 20), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)

    return np.concatenate([panel, frame_panel, keymap_panel], axis=0)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the interactive flagging viewer."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--data-dir", dest="data_dir", required=True,
                        help="Root data directory")
    parser.add_argument("--background", dest="background", default=None,
                        help="Path to pre-computed background .npy file")
    args = parser.parse_args()

    data_dir = args.data_dir

    print(f"Opening NDTiffGrid from {data_dir} ...")
    try:
        bf_path  = path_bf_pointer(data_dir)
        raw_grid = NDTiffGrid(bf_path)
    except Exception as exc:
        print(f"Error opening image data: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.background is not None:
        bg = np.load(args.background).astype(np.float32)
        print(f"  Loaded background from {args.background}")
    else:
        bg = _compute_background(raw_grid)

    bg_grid = NDTiffGrid(bf_path, background=bg)

    reader    = FrameReader(raw_grid)
    bg_reader = FrameReader(bg_grid)

    n_frames  = reader.n_frames
    img_shape = reader.img_shape
    print(f"  n_frames={n_frames}  shape={img_shape}")

    first_frame = reader.get_frame(0)
    _, scale    = _scale_to_fit(_normalize_frame(first_frame), DISPLAY_MAX)

    frame_idx = 0
    show_rois = True
    show_bg   = False
    boxes, masks, labels = _load_detections(frame_idx, data_dir)

    boxes, masks, labels = _filter_larvae(boxes, masks, labels)

    flagged: set[int] = _load_flagged(data_dir)
    dirty = False
    print(f"  Loaded {len(flagged)} previously flagged frames.")

    cv2.namedWindow("flag_detections", cv2.WINDOW_AUTOSIZE)

    while True:
        active_reader = bg_reader if show_bg else reader
        canvas = render_flag_frame(
            active_reader.get_frame(frame_idx),
            scale, frame_idx, n_frames, img_shape,
            show_rois, boxes, masks, labels,
            show_bg=show_bg,
            is_flagged=(frame_idx in flagged),
            n_flagged=len(flagged),
        )
        cv2.imshow("flag_detections", canvas)

        key = cv2.waitKey(0) & 0xFF

        if key in (KEY_QUIT, 27):  # q or Esc
            if dirty:
                _save_flagged(flagged, data_dir)
            break
        elif key == KEY_TOGGLE_ROIS:
            show_rois = not show_rois
        elif key == KEY_TOGGLE_BG:
            show_bg = not show_bg
        elif key == KEY_NEXT_FRAME:
            frame_idx = min(frame_idx + 1, n_frames - 1)
            boxes, masks, labels = _filter_larvae(*_load_detections(frame_idx, data_dir))
        elif key == KEY_PREV_FRAME:
            frame_idx = max(frame_idx - 1, 0)
            boxes, masks, labels = _filter_larvae(*_load_detections(frame_idx, data_dir))
        elif key == KEY_FLAG:
            if frame_idx in flagged:
                flagged.discard(frame_idx)
            else:
                flagged.add(frame_idx)
            dirty = True
        elif key == KEY_SAVE:
            _save_flagged(flagged, data_dir)
            dirty = False

    reader.close()
    bg_reader.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
