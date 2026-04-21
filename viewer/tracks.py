#!/usr/bin/env python3
"""
Keyboard-driven OpenCV viewer for inspecting per-frame detection results.

Reads a full NDTiffGrid image sequence via <data_dir>/bf_pointer and
optionally overlays per-frame ROI bounding boxes, segmentation masks, and
class labels loaded from <data_dir>/processing/.

A background thread pool pre-fetches frames in the direction of navigation
to hide disk I/O (Dask lazy-load + 4-tile stitch) from the render loop.

Press ``b`` to toggle between the raw frame and the background-subtracted
image that is actually passed to the detector.  If ``--background`` is not
supplied the background is computed on-the-fly from the first 100 frames.

Usage:
    python viewer/tracks.py -d <data_dir> [--background /path/to/bg.npy] [--display-max 1800] [--zoom 1.0]
"""

import argparse
import csv
import json
import sys
import threading
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Allow running from the repo root without an install step.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_rois, path_masks_frame, path_labels_frame, path_bf_pointer
from tracking.aux import path_trajectories
from tracking.detection import decode_masks, tighten_boxes
from pipemanager.imgstruct import NDTiffGrid

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
DISPLAY_MAX       = 1800
INFO_PANEL_HEIGHT = 50
KEYMAP_HEIGHT     = 30

FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.5
FONT_THICKNESS = 1

COLOR_BG        = (30, 30, 30)
COLOR_TEXT      = (220, 220, 220)
COLOR_KEYMAP_BG = (20, 20, 20)

# Class labels: 1=embryo → red, 2=larva → green (BGR)
LABEL_COLORS: dict[int, tuple[int, int, int]] = {
    1: (0, 0, 255),
    2: (0, 255, 0),
}
LABEL_NAMES: dict[int, str] = {1: "E", 2: "L"}
DEFAULT_COLOR = (0, 255, 255)

# ---------------------------------------------------------------------------
# Keybindings (hardcoded)
# ---------------------------------------------------------------------------
KEY_QUIT          = ord("q")
KEY_TOGGLE_ROIS   = ord("r")
KEY_PREV_FRAME    = ord("j")
KEY_NEXT_FRAME    = ord("k")
KEY_TOGGLE_BG     = ord("b")
KEY_TOGGLE_TRACKS = ord("t")

KEYMAP_LABEL = "j/k: prev/next  r: ROIs  t: tracks  b: bg-sub  q: quit"

# Number of frames of trajectory trail to draw behind current position.
_TRAIL_LEN = 30

# Distinct BGR colours for up to 20 tracks, cycling beyond that.
_TRACK_COLORS: list[tuple[int, int, int]] = [
    (255,  64,  64), (64, 255,  64), ( 64,  64, 255), (255, 255,  64),
    (255,  64, 255), ( 64, 255, 255), (255, 160,  32), ( 32, 160, 255),
    (160, 255,  32), (160,  32, 255), (255,  32, 160), ( 32, 255, 160),
    (200, 200, 200), (128,   0, 255), (  0, 128, 255), (255, 128,   0),
    (  0, 255, 128), (128, 255,   0), (255,   0, 128), (  0,   0, 180),
]

# Number of frames averaged to compute background on-the-fly.
_NUM_BG_FRAMES = 100

# ---------------------------------------------------------------------------
# Prefetching frame reader
# ---------------------------------------------------------------------------

class FrameReader:
    """LRU-cached NDTiffGrid reader with direction-aware background prefetch.

    After each ``get_frame`` call the travel direction is inferred from the
    previous access and ``PREFETCH_AHEAD`` frames ahead plus ``PREFETCH_BEHIND``
    frames behind are scheduled for loading in background threads.  The
    calling thread only blocks on a cache miss.

    Memory footprint: ``cache_size × H × W`` bytes (uint8).
    At 2048×2048 that is ~4 MB per frame; the default 10-frame cache uses ~40 MB.
    """

    PREFETCH_AHEAD  = 5
    PREFETCH_BEHIND = 2

    def __init__(self, grid: NDTiffGrid, cache_size: int = 10) -> None:
        """Initialise the reader and warm up the cache with frame 0.

        Parameters
        ----------
        grid : NDTiffGrid
            Loaded image grid; ``grid[i]`` triggers disk I/O.
        cache_size : int
            Maximum frames held in the LRU cache.
        """
        self._grid       = grid
        self.n_frames    = grid.sequence_size()
        self.img_shape   = grid.array_shape()  # (H, W)
        self._cache_size = cache_size
        self._cache  : OrderedDict[int, np.ndarray] = OrderedDict()
        self._pending: set[int] = set()
        self._lock       = threading.Lock()
        self._pool       = ThreadPoolExecutor(max_workers=4)
        self._last_idx   = 0
        self._direction  = 1  # +1 forward, -1 backward

        # Synchronously load frame 0 then prefetch the first few ahead.
        self._cache[0] = self._load(0)
        for i in range(1, min(self.PREFETCH_AHEAD + 1, self.n_frames)):
            self._schedule(i)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self, idx: int) -> np.ndarray:
        """Return the stitched uint8 frame at *idx* from disk.

        Parameters
        ----------
        idx : int
            Frame index.

        Returns
        -------
        np.ndarray
            Stitched uint8 frame with shape ``(H, W)``.
        """
        return self._grid[idx]

    def _bg_load(self, idx: int) -> None:
        """Background task: load *idx* and insert into the cache.

        Parameters
        ----------
        idx : int
            Frame index to load.
        """
        data = self._load(idx)
        with self._lock:
            self._pending.discard(idx)
            if idx not in self._cache:
                self._cache[idx] = data
                self._evict()

    def _schedule(self, idx: int) -> None:
        """Submit *idx* for background loading if not already cached or queued.

        Parameters
        ----------
        idx : int
            Frame index to schedule.
        """
        if not (0 <= idx < self.n_frames):
            return
        with self._lock:
            if idx not in self._cache and idx not in self._pending:
                self._pending.add(idx)
                self._pool.submit(self._bg_load, idx)

    def _evict(self) -> None:
        """Drop LRU entries beyond ``cache_size``.  Must be called with the lock held."""
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _prefetch_around(self, idx: int, direction: int) -> None:
        """Schedule prefetch ahead and behind *idx* in *direction*.

        Parameters
        ----------
        idx : int
            Current frame index.
        direction : int
            +1 for forward travel, -1 for backward.
        """
        for offset in range(1, self.PREFETCH_AHEAD + 1):
            self._schedule(idx + direction * offset)
        for offset in range(1, self.PREFETCH_BEHIND + 1):
            self._schedule(idx - direction * offset)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_frame(self, idx: int) -> np.ndarray:
        """Return frame *idx*, loading synchronously on a cache miss.

        After returning, prefetch is triggered around the new position in the
        inferred direction of travel.

        Parameters
        ----------
        idx : int
            Frame index in ``[0, n_frames)``.

        Returns
        -------
        np.ndarray
            Stitched uint8 frame with shape ``(H, W)``.
        """
        if idx != self._last_idx:
            self._direction = 1 if idx > self._last_idx else -1
            self._last_idx  = idx

        with self._lock:
            if idx in self._cache:
                self._cache.move_to_end(idx)
                frame = self._cache[idx]
            else:
                frame = None

        if frame is None:
            frame = self._load(idx)
            with self._lock:
                self._pending.discard(idx)
                self._cache[idx] = frame
                self._cache.move_to_end(idx)
                self._evict()

        self._prefetch_around(idx, self._direction)
        return frame

    def close(self) -> None:
        """Shut down the background prefetch thread pool."""
        self._pool.shutdown(wait=False)

# ---------------------------------------------------------------------------
# Trajectory loader and overlay
# ---------------------------------------------------------------------------

def _load_trajectories(
    data_dir: str,
) -> tuple[dict[int, list[tuple[int, float, float, bool]]], dict[int, list[tuple[int, float, float]]]]:
    """Load trajectories.csv and build per-frame and per-track lookups.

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
    traj_path = path_trajectories(data_dir)
    by_frame: dict[int, list[tuple[int, float, float, bool]]] = defaultdict(list)
    by_track: dict[int, list[tuple[int, float, float]]]       = defaultdict(list)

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


def _draw_tracks(
    bgr: np.ndarray,
    frame_idx: int,
    by_frame: dict[int, list[tuple[int, float, float, bool]]],
    by_track: dict[int, list[tuple[int, float, float]]],
    scale: float,
    trail_len: int = _TRAIL_LEN,
) -> np.ndarray:
    """Draw track trails and current-position labels on *bgr*.

    Each track gets a consistent colour.  A polyline shows the last
    *trail_len* positions; the current centroid is marked with a filled
    circle and the track ID is printed beside it.  Occluded centroids are
    drawn as hollow circles.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image (already scaled for display).
    frame_idx : int
        Current frame index.
    by_frame : dict
        Per-frame list of (track_id, cx, cy, occluded).
    by_track : dict
        Per-track list of (frame_idx, cx, cy) sorted by frame.
    scale : float
        Factor to convert original image coords to display coords.
    trail_len : int
        Number of past frames to include in the polyline trail.

    Returns
    -------
    np.ndarray
        BGR image with track overlay drawn.
    """
    out = bgr.copy()
    current = by_frame.get(frame_idx, [])

    for tid, cx, cy, occluded in current:
        color = _TRACK_COLORS[tid % len(_TRACK_COLORS)]

        # Draw trail polyline.
        trail = [(int(x * scale), int(y * scale))
                 for f, x, y in by_track[tid]
                 if frame_idx - trail_len <= f <= frame_idx]
        if len(trail) >= 2:
            pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], isClosed=False, color=color,
                          thickness=1, lineType=cv2.LINE_AA)

        # Draw current centroid.
        cx_d, cy_d = int(cx * scale), int(cy * scale)
        if occluded:
            cv2.circle(out, (cx_d, cy_d), 5, color, 1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(out, (cx_d, cy_d), 5, color, -1, lineType=cv2.LINE_AA)

        cv2.putText(out, str(tid), (cx_d + 7, cy_d - 4),
                    FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Per-frame detection loader
# ---------------------------------------------------------------------------

def _load_detections(
    frame_idx: int,
    data_dir: str,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Load bounding boxes, masks, and class labels for *frame_idx* if present.

    Files are read from ``<data_dir>/processing/``.  Missing files return
    ``None`` for the corresponding array so the caller can skip the overlay
    gracefully.

    Parameters
    ----------
    frame_idx : int
        Frame index.
    data_dir : str
        Root data directory.

    Returns
    -------
    tuple of (boxes, masks, labels)
        ``boxes``  : float array ``[N, 4]`` (x1,y1,x2,y2) or ``None``
        ``masks``  : uint8 array ``[N, H, W]`` or ``None``
        ``labels`` : int array ``[N]`` (1=embryo, 2=larva) or ``None``
    """
    # path_rois schema has no .npy suffix — np.save appends it automatically.
    rois_path   = path_rois(frame_idx, data_dir)
    masks_path  = path_masks_frame(frame_idx, data_dir)
    labels_path = path_labels_frame(frame_idx, data_dir)

    boxes  = np.load(str(rois_path))   if rois_path.exists()   else None
    labels = np.load(str(labels_path)) if labels_path.exists() else None

    masks: Optional[np.ndarray] = None
    if masks_path.exists():
        with open(str(masks_path), 'r') as fh:
            payload = json.load(fh)
        rles = payload.get('masks', [])
        masks = decode_masks(rles) if rles else None

    if boxes is not None and masks is not None and len(boxes) > 0:
        boxes = tighten_boxes(boxes, masks)

    return boxes, masks, labels


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Percentile-stretch a frame to uint8 using the (1, 99) percentile range.

    Parameters
    ----------
    frame : np.ndarray
        Input image of any numeric dtype.

    Returns
    -------
    np.ndarray
        uint8 array with values in ``[0, 255]``.
    """
    arr = np.asarray(frame, dtype=np.float32)
    lo, hi = np.percentile(arr, (1, 99))
    if hi == lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def _scale_to_fit(img: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
    """Scale *img* so its largest dimension does not exceed *max_dim*.

    Parameters
    ----------
    img : np.ndarray
        Input image.
    max_dim : int
        Maximum allowed size along any axis.

    Returns
    -------
    tuple of (scaled_img, scale_factor)
        ``scale_factor`` is 1.0 when the image already fits.
    """
    h, w = img.shape[:2]
    scale = min(max_dim / h, max_dim / w)
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=interp)
    return img, scale


def _draw_detections(
    bgr: np.ndarray,
    boxes: np.ndarray,
    masks: Optional[np.ndarray],
    labels: Optional[np.ndarray],
    scale: float,
) -> np.ndarray:
    """Draw semi-transparent mask fills and labelled bounding boxes on *bgr*.

    Parameters
    ----------
    bgr : np.ndarray
        BGR display image (already scaled for display).
    boxes : np.ndarray
        Bounding boxes ``[N, 4]`` in ``[x1, y1, x2, y2]`` format at the
        *original* (unscaled) image resolution.
    masks : np.ndarray or None
        Binary segmentation masks ``[N, H, W]``.
    labels : np.ndarray or None
        Integer class labels ``[N]`` (1=embryo, 2=larva).
    scale : float
        Scale factor applied to convert from original to display coordinates.

    Returns
    -------
    np.ndarray
        BGR image with overlay drawn.
    """
    overlay = bgr.copy()
    n = len(boxes)

    for i in range(n):
        lbl   = int(labels[i]) if labels is not None else 0
        color = LABEL_COLORS.get(lbl, DEFAULT_COLOR)
        x1, y1, x2, y2 = (boxes[i] * scale).astype(int)
        if masks is not None and i < len(masks):
            roi_view = overlay[y1:y2, x1:x2]
            if roi_view.size > 0:
                scaled_mask = cv2.resize(
                    masks[i].astype(np.uint8),
                    (roi_view.shape[1], roi_view.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                roi_view[scaled_mask == 1] = color

    result = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0)

    for i in range(n):
        lbl       = int(labels[i]) if labels is not None else 0
        color     = LABEL_COLORS.get(lbl, DEFAULT_COLOR)
        lbl_str   = LABEL_NAMES.get(lbl, "?")
        x1, y1, x2, y2 = (boxes[i] * scale).astype(int)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.putText(result, f"{lbl_str}{i}", (x1, max(y1 - 5, 10)),
                    FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)

    return result

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _make_info_panel(
    width: int,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    n_dets: Optional[int],
    show_bg: bool,
    show_tracks: bool = False,
    n_tracks: Optional[int] = None,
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
        Whether the ROI overlay is active.
    n_dets : int or None
        Number of detections on this frame, or ``None`` if unavailable.
    show_bg : bool
        Whether the background-subtracted image is shown.
    show_tracks : bool
        Whether the track overlay is active.
    n_tracks : int or None
        Number of active tracks on this frame, or ``None`` if unavailable.

    Returns
    -------
    np.ndarray
        BGR status panel.
    """
    panel = np.full((INFO_PANEL_HEIGHT, width, 3), COLOR_BG, dtype=np.uint8)
    h, w  = img_shape
    bg_tag = "  [BG-SUB]" if show_bg else ""
    line1  = f"Frame: {frame_idx}/{n_frames - 1}  |  Image: {w}x{h}{bg_tag}"

    roi_tag = f"ROIs: {'ON' if show_rois else 'OFF'}"
    if n_dets is not None:
        roi_tag += f" ({n_dets})"
    trk_tag = f"Tracks: {'ON' if show_tracks else 'OFF'}"
    if n_tracks is not None:
        trk_tag += f" ({n_tracks})"
    line2 = f"{roi_tag}  |  {trk_tag}"

    cv2.putText(panel, line1, (8, 17), FONT, FONT_SCALE,
                (0, 200, 255) if show_bg else COLOR_TEXT,
                FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(panel, line2, (8, 38), FONT, FONT_SCALE,
                COLOR_TEXT, FONT_THICKNESS, cv2.LINE_AA)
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


def render_frame(
    frame: np.ndarray,
    scale: float,
    frame_idx: int,
    n_frames: int,
    img_shape: tuple[int, int],
    show_rois: bool,
    boxes: Optional[np.ndarray],
    masks: Optional[np.ndarray],
    labels: Optional[np.ndarray],
    show_tracks: bool = False,
    by_frame: Optional[dict] = None,
    by_track: Optional[dict] = None,
    show_bg: bool = False,
) -> np.ndarray:
    """Compose the full display canvas for one frame.

    Parameters
    ----------
    frame : np.ndarray
        Grayscale frame (uint8 or uint16).  Pass the bg-subtracted frame when
        *show_bg* is ``True`` so the info panel tag matches the image content.
    scale : float
        Display scale factor (pre-computed once from the first frame).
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
    show_tracks : bool
        Whether to draw trajectory trails and track-ID labels.
    by_frame : dict or None
        Per-frame trajectory lookup (from ``_load_trajectories``).
    by_track : dict or None
        Per-track trajectory lookup (from ``_load_trajectories``).
    show_bg : bool
        Whether *frame* is the background-subtracted detector input.

    Returns
    -------
    np.ndarray
        Composed BGR canvas (info panel / image / keymap).
    """
    gray     = _normalize_frame(frame)
    bgr_full = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w     = bgr_full.shape[:2]
    interp   = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    bgr_scaled = cv2.resize(bgr_full, (int(w * scale), int(h * scale)),
                            interpolation=interp)

    if show_rois and boxes is not None and len(boxes) > 0:
        frame_panel = _draw_detections(bgr_scaled, boxes, masks, labels, scale)
    else:
        frame_panel = bgr_scaled

    if show_tracks and by_frame is not None and by_track is not None:
        frame_panel = _draw_tracks(frame_panel, frame_idx, by_frame, by_track, scale)

    width    = frame_panel.shape[1]
    n_dets   = len(boxes) if boxes is not None else None
    n_tracks = len(by_frame.get(frame_idx, [])) if by_frame is not None else None

    info_panel   = _make_info_panel(width, frame_idx, n_frames, img_shape,
                                    show_rois, n_dets, show_bg,
                                    show_tracks=show_tracks, n_tracks=n_tracks)
    keymap_panel = _make_keymap_panel(width)

    return np.concatenate([info_panel, frame_panel, keymap_panel], axis=0)

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _compute_background(grid: NDTiffGrid, n_frames: int = _NUM_BG_FRAMES) -> np.ndarray:
    """Compute a background image by averaging randomly sampled frames from the last third.

    Parameters
    ----------
    grid : NDTiffGrid
        Raw (no-background) grid to sample from.
    n_frames : int
        Number of frames to average.

    Returns
    -------
    np.ndarray
        Float32 background array with shape ``(H, W)``.
    """
    total = grid.sequence_size()
    start = total - total // 3
    pool = list(range(start, total))
    n = min(n_frames, len(pool))
    indices = sorted(np.random.choice(pool, size=n, replace=False).tolist())
    print(f"  Computing background from {n} frames sampled from last third ({start}–{total - 1}) ...")
    stack = np.stack([grid._get_raw(i) for i in indices], axis=0)
    return stack.mean(axis=0).astype(np.float32)


def main() -> None:
    """Parse arguments and run the interactive frame viewer."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-d", "--data-dir",
        dest="data_dir",
        required=True,
        help="Root data directory (must contain a bf_pointer file or symlink)",
    )
    parser.add_argument(
        "--display-max",
        dest="display_max",
        type=int,
        default=DISPLAY_MAX,
        help=(
            "Maximum pixel dimension for the display window "
            f"(default: {DISPLAY_MAX}).  Images smaller than this are "
            "upscaled; larger images are downscaled."
        ),
    )
    parser.add_argument(
        "--background",
        dest="background",
        default=None,
        help=(
            "Path to a pre-computed background .npy file for bg-subtracted "
            "view (press b to toggle).  When omitted the background is "
            "computed on-the-fly from the first 100 frames."
        ),
    )
    parser.add_argument(
        "--zoom",
        dest="zoom",
        type=float,
        default=1.0,
        help="Display zoom factor relative to fit-to-screen (default: 1.0)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir

    print(f"Opening NDTiffGrid from {data_dir} ...")
    try:
        bf_path  = path_bf_pointer(data_dir)
        raw_grid = NDTiffGrid(bf_path)
    except Exception as exc:
        print(f"Error opening image data: {exc}", file=sys.stderr)
        sys.exit(1)

    # Build the background-subtracted grid for the detector-input view.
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
    img_h, img_w = img_shape
    print(f"  n_frames={n_frames}  shape={img_shape}")

    display_max = args.display_max

    base_scale = min(display_max / img_h, display_max / img_w)
    scale      = base_scale * args.zoom
    print(f"  Display scale: {scale:.3f}x (zoom={args.zoom}, base={base_scale:.3f})")

    print("  Loading trajectories ...")
    by_frame, by_track = _load_trajectories(data_dir)
    if by_track:
        print(f"  Loaded {len(by_track)} tracks across {len(by_frame)} frames")
    else:
        print("  No trajectories found — run the tracker first to enable track overlay")

    frame_idx   = 0
    show_rois   = True
    show_bg     = False
    show_tracks = False
    boxes, masks, labels = _load_detections(frame_idx, data_dir)

    cv2.namedWindow("tracks_viewer", cv2.WINDOW_AUTOSIZE)

    while True:
        active_reader = bg_reader if show_bg else reader
        canvas = render_frame(
            active_reader.get_frame(frame_idx),
            scale, frame_idx, n_frames, img_shape,
            show_rois, boxes, masks, labels,
            show_tracks=show_tracks,
            by_frame=by_frame,
            by_track=by_track,
            show_bg=show_bg,
        )
        cv2.imshow("tracks_viewer", canvas)

        key = cv2.waitKey(0) & 0xFF

        if key in (KEY_QUIT, 27):  # q or Esc
            break
        elif key == KEY_TOGGLE_ROIS:
            show_rois = not show_rois
        elif key == KEY_TOGGLE_TRACKS:
            show_tracks = not show_tracks
        elif key == KEY_TOGGLE_BG:
            show_bg = not show_bg
        elif key == KEY_NEXT_FRAME:
            frame_idx = min(frame_idx + 1, n_frames - 1)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)
        elif key == KEY_PREV_FRAME:
            frame_idx = max(frame_idx - 1, 0)
            boxes, masks, labels = _load_detections(frame_idx, data_dir)

    reader.close()
    bg_reader.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
