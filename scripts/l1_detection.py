#!/usr/bin/env python3
"""
@name: l1_detection.py
@description: Runs L1-pipeline detection on bright-field microscopy NDTiff grid
data using a Mask R-CNN detector.  Two separate detectors are supported:

  embryo  — detects embryos (label 1);
            num_classes=2 (background + 1).
  larva   — detects free post-hatch L1 worms (label 1);
            num_classes=2 (background + 1).

Iterates over all (or a chunk of) time points, produces per-frame ROI boxes,
binary masks, and class labels, and writes them as .npy / .json files under
``<data_dir>/processing/embryo/`` or ``<data_dir>/processing/larval/``.

Inference is performed on **raw** BF frames (no background subtraction) so
that preprocessing matches training conditions.

Modes
-----
detect          : Run detection over all frames and save rois/masks/labels.
validate        : Sample 4 frames and plot predicted boxes for visual QC.
parallel_detect : Run detection on a chunk of frames (job_id / num_jobs).

Usage
-----
    python l1_detection.py -m detect -d <data_dir> --detector embryo \\
        --model_path <path> --roi_x 80 --roi_y 80

    python l1_detection.py -m detect -d <data_dir> --detector larva \\
        --model_path <path> --roi_x 80 --roi_y 80

    python l1_detection.py -m validate -d <data_dir> --detector embryo

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import os
import argparse
import json
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging

import numpy as np
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
import torch
from torchvision import transforms as T

# Allow running from the repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import (
    path_embryo_rois, path_embryo_masks, path_embryo_labels,
    path_larval_rois, path_larval_masks, path_larval_labels,
    path_embryo_rois_fixed, path_embryo_rois_fixed_validation,
)
from tracking.aux import path_bf_pointer, setup_logging
from tracking.detection import load_maskrcnn, predict_detection_bb, plot_boxes_on_image, encode_masks, center_crop_frame

from pipemanager.imgstruct import NDTiffGrid


# Per-detector configuration
_DETECTOR_CFG = {
    'embryo': {
        'num_classes': 2,
        'path_rois':   path_embryo_rois,
        'path_masks':  path_embryo_masks,
        'path_labels': path_embryo_labels,
    },
    'larva': {
        'num_classes': 2,
        'path_rois':   path_larval_rois,
        'path_masks':  path_larval_masks,
        'path_labels': path_larval_labels,
    },
}

_NUM_BG_FRAMES = 100   # kept for validate() backwards-compat; unused in detect


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    """Convert a uint8 HxW array to a float32 CHW tensor in [0, 1].

    Parameters
    ----------
    img : np.ndarray
        8-bit grayscale image with shape ``(H, W)``.

    Returns
    -------
    torch.Tensor
        Float tensor with shape ``(1, H, W)`` and values in ``[0, 1]``.
    """
    return T.functional.to_tensor(img)


def _save_frame(
        i: int,
        boxes: np.ndarray,
        masks,
        labels,
        out_dir: str,
        path_rois_fn,
        path_masks_fn,
        path_labels_fn,
) -> None:
    """Write per-frame detection outputs to disk.

    Parameters
    ----------
    i : int
        Frame index.
    boxes : np.ndarray
        Detected bounding boxes, shape ``(N, 4)``.
    masks : np.ndarray or None
        Binary masks for each detection; ``None`` if no detections.
    labels : np.ndarray or None
        Class labels for each detection; ``None`` if no detections.
    out_dir : str
        Directory under which outputs are written (may differ from data_dir
        when ``--out-dir`` is supplied).
    path_rois_fn : callable
        Detector-specific path function for ROI files.
    path_masks_fn : callable
        Detector-specific path function for mask JSON files.
    path_labels_fn : callable
        Detector-specific path function for label files.
    """
    np.save(str(path_rois_fn(i, out_dir)), boxes)
    if masks is not None:
        payload = {
            'boxes': boxes.tolist(),
            'labels': labels.tolist() if labels is not None else [],
            'masks': encode_masks(masks),
        }
        with open(str(path_masks_fn(i, out_dir)), 'w') as fh:
            json.dump(payload, fh)
    if labels is not None:
        np.save(str(path_labels_fn(i, out_dir)), labels)


def detect(
        data_dir: str,
        detector: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        threshold: float = 0.5,
        crop_h: int = 0,
        crop_w: int = 0,
        out_dir: Optional[str] = None,
        clahe: bool = False,
        clahe_clip: float = 2.0,
        clahe_tile: int = 8,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run Mask R-CNN detection over all frames and save per-frame results.

    Reads raw BF frames from the NDTiff grid via ``<data_dir>/bf_pointer``
    (no background subtraction — inference preprocessing must match training).

    Per-frame outputs are written to detector-specific subdirectories under
    *out_dir* (defaults to *data_dir* when not supplied):

    * embryo: ``<out_dir>/processing/embryo/{rois,masks,labels}/``
    * larva:  ``<out_dir>/processing/larval/{rois,masks,labels}/``

    Frames are processed sequentially — load, infer, save — one at a time
    to avoid combined CPU+GPU power spikes that can trigger thermal or PSU
    protection shutdowns.

    When *crop_h* and *crop_w* are both non-zero each frame is center-cropped
    before inference and detected box coordinates are translated back to
    full-image space before saving.

    Parameters
    ----------
    data_dir : str
        Root data directory (source of BF images).
    detector : str
        Which detector to run: ``'embryo'`` or ``'larva'``.
    model_path : str
        Path to the Mask R-CNN checkpoint (``.pth``).
    roi_x : int
        ROI width in pixels.
    roi_y : int
        ROI height in pixels.
    threshold : float
        Detection confidence threshold (default 0.5).
    crop_h : int
        Center-crop height in pixels; 0 disables cropping (default 0).
    crop_w : int
        Center-crop width in pixels; 0 disables cropping (default 0).
    out_dir : str, optional
        Root directory for detection outputs.  Defaults to *data_dir* so
        existing behaviour is preserved.  Supply a different path to write
        an experimental run without overwriting the baseline data.
    clahe : bool
        Apply CLAHE contrast enhancement before inference (default False).
    clahe_clip : float
        CLAHE clip limit (default 2.0).
    clahe_tile : int
        CLAHE tile grid size in pixels, square (default 8).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, f'l1-detection-{detector}')

    out_dir = out_dir or data_dir
    cfg = _DETECTOR_CFG[detector]

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()
    logger.info(f'Loaded NDTiffGrid: {n_frames} frames, shape {grid.array_shape()}')
    if out_dir != data_dir:
        logger.info(f'Output redirected to: {out_dir}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f'Using device: {device}')
    logger.info(f'Loading {detector} model: {model_path}')
    model = load_maskrcnn(
        model_path,
        num_classes=cfg['num_classes'],
        device=device,
        rpn_pre_nms_top_n_test=200,
        rpn_post_nms_top_n_test=100,
        box_detections_per_img=20,
    )

    clahe_obj = None
    if clahe:
        clahe_obj = cv2.createCLAHE(clipLimit=clahe_clip,
                                     tileGridSize=(clahe_tile, clahe_tile))
        logger.info(f'CLAHE enabled: clip={clahe_clip}, tile={clahe_tile}')

    box_dims = (roi_x, roi_y)
    img_dims = (crop_h, crop_w) if (crop_h > 0 and crop_w > 0) else grid.array_shape()
    if crop_h > 0 and crop_w > 0:
        logger.info(f'Center crop enabled: {crop_h}×{crop_w} (inference in crop-space; boxes saved in full-image space)')

    for i in tqdm(range(n_frames), desc=f'Detecting ({detector})'):
        raw = grid[i]
        x0, y0 = 0, 0
        if crop_h > 0 and crop_w > 0:
            raw, x0, y0 = center_crop_frame(raw, crop_h, crop_w)

        if clahe_obj is not None:
            if raw.dtype != np.uint8:
                raw = (raw / raw.max() * 255).astype(np.uint8) if raw.max() > 0 else raw.astype(np.uint8)
            raw = clahe_obj.apply(raw)

        tensor = _to_tensor(raw).to(device)
        with torch.no_grad():
            pred = model([tensor])[0]
        del tensor

        boxes, masks, labels = predict_detection_bb(pred, threshold, box_dims, img_dims)
        del pred

        if x0 != 0 or y0 != 0:
            boxes[:, [0, 2]] += x0
            boxes[:, [1, 3]] += y0

        _save_frame(i, boxes, masks, labels, out_dir,
                    cfg['path_rois'], cfg['path_masks'], cfg['path_labels'])

    logger.info(f'{detector} detection complete.')


def detect_once(
        data_dir: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        threshold: float = 0.5,
        crop_h: int = 0,
        crop_w: int = 0,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run embryo detection on frame 0 only and save fixed ROI boxes.

    Embryos are stationary across all frames, so a single detection on
    the first frame is sufficient.  The resulting N×4 bounding-box array
    is saved to ``<data_dir>/processing/embryo/rois_fixed.npy`` and
    reused by downstream scripts for all time points.

    When *crop_h* and *crop_w* are both non-zero frame 0 is center-cropped
    before inference and detected box coordinates are translated back to
    full-image space before saving.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    model_path : str
        Path to the embryo Mask R-CNN checkpoint (``.pth``).
    roi_x : int
        ROI width in pixels.
    roi_y : int
        ROI height in pixels.
    threshold : float
        Detection confidence threshold (default 0.5).
    crop_h : int
        Center-crop height in pixels; 0 disables cropping (default 0).
    crop_w : int
        Center-crop width in pixels; 0 disables cropping (default 0).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'l1-detection-embryo-once')

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    logger.info(f'Loaded NDTiffGrid: {grid.sequence_size()} frames, shape {grid.array_shape()}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f'Using device: {device}')
    logger.info(f'Loading embryo model: {model_path}')
    model = load_maskrcnn(
        model_path,
        num_classes=_DETECTOR_CFG['embryo']['num_classes'],
        device=device,
        rpn_pre_nms_top_n_test=200,
        rpn_post_nms_top_n_test=100,
        box_detections_per_img=20,
    )

    raw = grid[0]
    if crop_h > 0 and crop_w > 0:
        raw, x0, y0 = center_crop_frame(raw, crop_h, crop_w)
        img_dims = (crop_h, crop_w)
        logger.info(f'Center crop enabled: {crop_h}×{crop_w}')
    else:
        x0, y0 = 0, 0
        img_dims = grid.array_shape()

    tensor = _to_tensor(raw).to(device)
    with torch.no_grad():
        pred = model([tensor])[0]

    boxes, _, _ = predict_detection_bb(pred, threshold, (roi_x, roi_y), img_dims)
    if x0 != 0 or y0 != 0:
        boxes[:, [0, 2]] += x0
        boxes[:, [1, 3]] += y0

    out_path = path_embryo_rois_fixed(data_dir)
    np.save(str(out_path), boxes)
    logger.info(f'Detected {len(boxes)} embryos in frame 0. Saved to {out_path}')


def validate_once(
        data_dir: str,
        crop_h: int = 0,
        crop_w: int = 0,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Load saved fixed embryo ROIs and write an annotated validation image.

    Reads ``processing/embryo/rois_fixed.npy`` and overlays the bounding boxes
    on frame 0 of the NDTiff grid.  The annotated image is saved to
    ``validation/embryo_detection_frame0.png``.

    When *crop_h* and *crop_w* are non-zero a white rectangle marking the crop
    region is drawn on the full-frame image for visual verification.

    Requires that ``detect_once`` has already been run for this dataset.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    crop_h : int
        Center-crop height passed to ``detect_once``; used only to draw the
        crop region on the validation image (default 0 = no rectangle).
    crop_w : int
        Center-crop width passed to ``detect_once`` (default 0).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'l1-detection-embryo-once')

    rois_path = path_embryo_rois_fixed(data_dir)
    if not rois_path.exists():
        raise FileNotFoundError(
            f'rois_fixed.npy not found at {rois_path}. Run detect_once first.'
        )
    boxes = np.load(str(rois_path))
    logger.info(f'Loaded {len(boxes)} fixed embryo ROIs from {rois_path}')

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    img = grid[0]

    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = (arr / arr.max() * 255).astype(np.uint8) if arr.max() > 0 else arr.astype(np.uint8)
    display = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    if crop_h > 0 and crop_w > 0:
        H, W = arr.shape
        cy0 = (H - crop_h) // 2
        cx0 = (W - crop_w) // 2
        cv2.rectangle(display, (cx0, cy0), (cx0 + crop_w, cy0 + crop_h), (255, 255, 255), 2)
        cv2.putText(display, 'crop region', (cx0 + 4, cy0 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)
        color = colors[i % len(colors)]
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, str(i), (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    out_path = path_embryo_rois_fixed_validation(data_dir)
    cv2.imwrite(str(out_path), display)
    logger.info(f'Saved validation image to {out_path}')


def validate(
        data_dir: str,
        detector: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Sample 4 frames and display predicted bounding boxes for visual QC.

    Loads saved rois and labels from the detector-specific subdirectory for 4
    randomly chosen frames and plots them on the corresponding raw images.
    Requires that ``detect`` has already been run for the given *detector*.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    detector : str
        Which detector's outputs to validate: ``'embryo'`` or ``'larva'``.
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, f'l1-detection-{detector}')

    cfg = _DETECTOR_CFG[detector]

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()

    rdx = np.random.randint(0, n_frames, size=4)
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    for ax, idx in zip(axes.flatten(), rdx):
        rois_path = cfg['path_rois'](idx, data_dir)
        labels_path = cfg['path_labels'](idx, data_dir)
        if not rois_path.exists():
            ax.set_title(f'Frame {idx}: no detections saved')
            continue
        boxes = np.load(str(rois_path))
        labels = np.load(str(labels_path)) - 1 if labels_path.exists() else None
        plot_boxes_on_image(boxes, grid[idx], ax=ax, color=['r', 'b'], labels=labels)
        ax.set_title(f'Frame {idx}')

    plt.tight_layout()
    plt.show()
    logger.info(f'{detector} validation plot displayed.')


def parallel_detect(
        data_dir: str,
        detector: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        threshold: float = 0.5,
        job_id: int = 0,
        num_jobs: int = 1,
        crop_h: int = 0,
        crop_w: int = 0,
        out_dir: Optional[str] = None,
        clahe: bool = False,
        clahe_clip: float = 2.0,
        clahe_tile: int = 8,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run detection on a chunk of frames identified by *job_id* / *num_jobs*.

    Splits the full frame range into *num_jobs* chunks and processes only
    chunk *job_id* (0-indexed).  Intended for parallel execution across
    multiple processes or cluster jobs.  Within each job frames are processed
    sequentially (load, infer, save) one at a time.

    When *crop_h* and *crop_w* are both non-zero each frame is center-cropped
    before inference and detected box coordinates are translated back to
    full-image space before saving.

    Parameters
    ----------
    data_dir : str
        Root data directory (source of BF images).
    detector : str
        Which detector to run: ``'embryo'`` or ``'larva'``.
    model_path : str
        Path to the Mask R-CNN checkpoint.
    roi_x : int
        ROI width in pixels.
    roi_y : int
        ROI height in pixels.
    threshold : float
        Detection confidence threshold (default 0.5).
    job_id : int
        0-indexed chunk index (default 0).
    num_jobs : int
        Total number of chunks (default 1).
    crop_h : int
        Center-crop height in pixels; 0 disables cropping (default 0).
    crop_w : int
        Center-crop width in pixels; 0 disables cropping (default 0).
    out_dir : str, optional
        Root directory for detection outputs.  Defaults to *data_dir*.
    clahe : bool
        Apply CLAHE contrast enhancement before inference (default False).
    clahe_clip : float
        CLAHE clip limit (default 2.0).
    clahe_tile : int
        CLAHE tile grid size in pixels, square (default 8).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, f'l1-detection-{detector}-{job_id}')

    out_dir = out_dir or data_dir
    cfg = _DETECTOR_CFG[detector]

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()
    all_indices = list(range(n_frames))
    k, m = divmod(n_frames, num_jobs)
    chunks = [
        all_indices[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]
        for i in range(num_jobs)
    ]
    chunk = chunks[job_id]

    logger.info(f'Job {job_id}/{num_jobs} ({detector}): processing {len(chunk)} frames')
    if out_dir != data_dir:
        logger.info(f'Output redirected to: {out_dir}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f'Using device: {device}')
    model = load_maskrcnn(
        model_path,
        num_classes=cfg['num_classes'],
        device=device,
        rpn_pre_nms_top_n_test=200,
        rpn_post_nms_top_n_test=100,
        box_detections_per_img=20,
    )

    clahe_obj = None
    if clahe:
        clahe_obj = cv2.createCLAHE(clipLimit=clahe_clip,
                                     tileGridSize=(clahe_tile, clahe_tile))
        logger.info(f'CLAHE enabled: clip={clahe_clip}, tile={clahe_tile}')

    box_dims = (roi_x, roi_y)
    img_dims = (crop_h, crop_w) if (crop_h > 0 and crop_w > 0) else grid.array_shape()
    if crop_h > 0 and crop_w > 0:
        logger.info(f'Center crop enabled: {crop_h}×{crop_w}')

    for i in tqdm(chunk, desc=f'Job {job_id} ({detector})'):
        raw = grid[i]
        x0, y0 = 0, 0
        if crop_h > 0 and crop_w > 0:
            raw, x0, y0 = center_crop_frame(raw, crop_h, crop_w)

        if clahe_obj is not None:
            if raw.dtype != np.uint8:
                raw = (raw / raw.max() * 255).astype(np.uint8) if raw.max() > 0 else raw.astype(np.uint8)
            raw = clahe_obj.apply(raw)

        tensor = _to_tensor(raw).to(device)
        with torch.no_grad():
            pred = model([tensor])[0]
        del tensor

        boxes, masks, labels = predict_detection_bb(pred, threshold, box_dims, img_dims)
        del pred

        if x0 != 0 or y0 != 0:
            boxes[:, [0, 2]] += x0
            boxes[:, [1, 3]] += y0

        _save_frame(i, boxes, masks, labels, out_dir,
                    cfg['path_rois'], cfg['path_masks'], cfg['path_labels'])

    logger.info(f'Job {job_id} ({detector}) complete.')


if __name__ == '__main__':
    MODES = {
        name: obj
        for name, obj in getmembers(sys.modules[__name__], isfunction)
        if not name.startswith('_')
    }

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
                        help='Root data directory (bf_pointer must exist here)')

    parser.add_argument('--detector',
                        dest='detector',
                        choices=list(_DETECTOR_CFG.keys()),
                        required=True,
                        help='Which detector to run: embryo or larva')

    parser.add_argument('--model_path',
                        dest='model_path',
                        default=None,
                        required=False,
                        help='Path to Mask R-CNN checkpoint (required for detect)')

    parser.add_argument('--roi_x',
                        dest='roi_x',
                        type=int,
                        default=40,
                        required=False,
                        help='ROI width in pixels (default: 40)')

    parser.add_argument('--roi_y',
                        dest='roi_y',
                        type=int,
                        default=40,
                        required=False,
                        help='ROI height in pixels (default: 40)')

    parser.add_argument('--threshold',
                        dest='threshold',
                        type=float,
                        default=0.5,
                        required=False,
                        help='Detection confidence threshold (default: 0.5)')

    parser.add_argument('--job_id',
                        dest='job_id',
                        type=int,
                        default=0,
                        required=False,
                        help='Chunk index for parallel_detect (default: 0)')

    parser.add_argument('--num_jobs',
                        dest='num_jobs',
                        type=int,
                        default=1,
                        required=False,
                        help='Total chunks for parallel_detect (default: 1)')

    parser.add_argument('--crop_h',
                        dest='crop_h',
                        type=int,
                        default=0,
                        required=False,
                        help='Center-crop height in pixels before inference (0 = no crop, default: 0)')

    parser.add_argument('--crop_w',
                        dest='crop_w',
                        type=int,
                        default=0,
                        required=False,
                        help='Center-crop width in pixels before inference (0 = no crop, default: 0)')

    parser.add_argument('--out-dir',
                        dest='out_dir',
                        default=None,
                        required=False,
                        help='Write detection outputs here instead of data_dir (reads still use data_dir)')

    parser.add_argument('--clahe',
                        dest='clahe',
                        action='store_true',
                        default=False,
                        help='Apply CLAHE contrast enhancement before inference')

    parser.add_argument('--clahe-clip',
                        dest='clahe_clip',
                        type=float,
                        default=2.0,
                        required=False,
                        help='CLAHE clip limit (default: 2.0)')

    parser.add_argument('--clahe-tile',
                        dest='clahe_tile',
                        type=int,
                        default=8,
                        required=False,
                        help='CLAHE tile grid size in pixels, square (default: 8)')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
