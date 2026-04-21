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
import itertools
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging
import threading
import queue
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed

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


def _save_worker(
        save_q: queue.Queue,
        path_rois_fn,
        path_masks_fn,
        path_labels_fn,
) -> None:
    """Consume result tuples from *save_q* and write per-frame output files.

    Runs in a background thread to overlap disk I/O with GPU inference on the
    main thread.  A ``None`` sentinel signals that all frames have been processed.

    Parameters
    ----------
    save_q : queue.Queue
        Queue of ``(i, boxes, masks, labels, data_dir)`` tuples.
    path_rois_fn : callable
        Detector-specific path function for ROI files.
    path_masks_fn : callable
        Detector-specific path function for mask JSON files.
    path_labels_fn : callable
        Detector-specific path function for label files.
    """
    while True:
        item = save_q.get()
        if item is None:
            break
        i, boxes, masks, labels, data_dir = item
        np.save(str(path_rois_fn(i, data_dir)), boxes)
        if masks is not None:
            payload = {
                'boxes': boxes.tolist(),
                'labels': labels.tolist() if labels is not None else [],
                'masks': encode_masks(masks),
            }
            with open(str(path_masks_fn(i, data_dir)), 'w') as fh:
                json.dump(payload, fh)
        if labels is not None:
            np.save(str(path_labels_fn(i, data_dir)), labels)


def _loader_worker(
        grid: NDTiffGrid,
        indices: list,
        q: queue.Queue,
        num_threads: int = 4,
        crop_h: int = 0,
        crop_w: int = 0,
) -> None:
    """Load frames from *grid* concurrently and push ``(idx, tensor, x0, y0)`` tuples to *q*.

    Uses a ``ThreadPoolExecutor`` to issue multiple tile reads in parallel,
    overlapping network round-trips across frames.  Frames are enqueued as
    soon as they finish loading (out-of-order delivery is fine because
    detection and saving are per-frame independent).  Pushes ``None`` as a
    sentinel after all frames have been enqueued.

    When *crop_h* and *crop_w* are both non-zero the raw frame is cropped to
    a centered ``(crop_h × crop_w)`` region before tensor conversion; the crop
    origin ``(x0, y0)`` is included in each enqueued tuple so the consumer
    can translate detected boxes back to full-image coordinates.

    Parameters
    ----------
    grid : NDTiffGrid
        Loaded image grid; ``grid[i]`` triggers the disk read and tile stitch.
    indices : list[int]
        Frame indices to load.
    q : queue.Queue
        Bounded queue shared with the inference thread.  ``maxsize`` controls
        how many pre-loaded tensors can be buffered before the loader blocks.
    num_threads : int
        Number of concurrent loader threads (default 4).
    crop_h : int
        Center-crop height in pixels; 0 disables cropping (default 0).
    crop_w : int
        Center-crop width in pixels; 0 disables cropping (default 0).
    """
    def _load(i: int) -> tuple[int, torch.Tensor, int, int]:
        raw = grid[i]
        if crop_h > 0 and crop_w > 0:
            raw, x0, y0 = center_crop_frame(raw, crop_h, crop_w)
        else:
            x0, y0 = 0, 0
        return i, _to_tensor(raw), x0, y0

    # Keep at most num_threads*2 futures in flight so completed results
    # (full image tensors) cannot accumulate unboundedly in RAM while
    # q.put() blocks waiting for the inference thread to drain the queue.
    max_inflight = num_threads * 2
    idx_iter = iter(indices)

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        pending: dict = {}
        for i in itertools.islice(idx_iter, max_inflight):
            pending[executor.submit(_load, i)] = i

        while pending:
            done_set = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            ).done
            for fut in done_set:
                del pending[fut]
                q.put(fut.result())  # blocks if queue full — backpressure to loader
                try:
                    i = next(idx_iter)
                    pending[executor.submit(_load, i)] = i
                except StopIteration:
                    pass

    q.put(None)  # sentinel — signals the consumer that loading is complete


def detect(
        data_dir: str,
        detector: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        threshold: float = 0.5,
        load_threads: int = 4,
        crop_h: int = 0,
        crop_w: int = 0,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run Mask R-CNN detection over all frames and save per-frame results.

    Reads raw BF frames from the NDTiff grid via ``<data_dir>/bf_pointer``
    (no background subtraction — inference preprocessing must match training).

    Per-frame outputs are written to detector-specific subdirectories:

    * embryo: ``<data_dir>/processing/embryo/{rois,masks,labels}/``
    * larva:  ``<data_dir>/processing/larval/{rois,masks,labels}/``

    When *crop_h* and *crop_w* are both non-zero each frame is center-cropped
    before inference and detected box coordinates are translated back to
    full-image space before saving.

    Parameters
    ----------
    data_dir : str
        Root data directory.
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
    load_threads : int
        Number of concurrent frame loader threads (default 4).  Increase to
        better utilise available network bandwidth when reading from a remote
        drive.
    crop_h : int
        Center-crop height in pixels; 0 disables cropping (default 0).
    crop_w : int
        Center-crop width in pixels; 0 disables cropping (default 0).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, f'l1-detection-{detector}')

    cfg = _DETECTOR_CFG[detector]

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()
    logger.info(f'Loaded NDTiffGrid: {n_frames} frames, shape {grid.array_shape()}')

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

    box_dims = (roi_x, roi_y)
    img_dims = (crop_h, crop_w) if (crop_h > 0 and crop_w > 0) else grid.array_shape()
    if crop_h > 0 and crop_w > 0:
        logger.info(f'Center crop enabled: {crop_h}×{crop_w} (inference in crop-space; boxes saved in full-image space)')

    load_q: queue.Queue = queue.Queue(maxsize=load_threads * 8)
    loader = threading.Thread(
        target=_loader_worker,
        args=(grid, list(range(n_frames)), load_q, load_threads),
        kwargs={'crop_h': crop_h, 'crop_w': crop_w},
        daemon=True,
    )
    loader.start()

    save_q: queue.Queue = queue.Queue(maxsize=32)
    saver = threading.Thread(
        target=_save_worker,
        args=(save_q, cfg['path_rois'], cfg['path_masks'], cfg['path_labels']),
        daemon=True,
    )
    saver.start()

    with tqdm(total=n_frames, desc=f'Detecting ({detector})') as pbar:
        while True:
            item = load_q.get()
            if item is None:
                break
            i, tensor, x0, y0 = item
            tensor = tensor.to(device)
            with torch.no_grad():
                pred = model([tensor])[0]
            boxes, masks, labels = predict_detection_bb(pred, threshold, box_dims, img_dims)
            if x0 != 0 or y0 != 0:
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
            save_q.put((i, boxes, masks, labels, data_dir))
            pbar.update(1)

    save_q.put(None)
    loader.join()
    saver.join()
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
        load_threads: int = 4,
        crop_h: int = 0,
        crop_w: int = 0,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run detection on a chunk of frames identified by *job_id* / *num_jobs*.

    Splits the full frame range into *num_jobs* chunks and processes only
    chunk *job_id* (0-indexed).  Intended for parallel execution across
    multiple processes or cluster jobs.

    When *crop_h* and *crop_w* are both non-zero each frame is center-cropped
    before inference and detected box coordinates are translated back to
    full-image space before saving.

    Parameters
    ----------
    data_dir : str
        Root data directory.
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
    load_threads : int
        Number of concurrent frame loader threads (default 4).
    crop_h : int
        Center-crop height in pixels; 0 disables cropping (default 0).
    crop_w : int
        Center-crop width in pixels; 0 disables cropping (default 0).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, f'l1-detection-{detector}-{job_id}')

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
    box_dims = (roi_x, roi_y)
    img_dims = (crop_h, crop_w) if (crop_h > 0 and crop_w > 0) else grid.array_shape()
    if crop_h > 0 and crop_w > 0:
        logger.info(f'Center crop enabled: {crop_h}×{crop_w}')

    load_q: queue.Queue = queue.Queue(maxsize=load_threads * 8)
    loader = threading.Thread(
        target=_loader_worker,
        args=(grid, chunk, load_q, load_threads),
        kwargs={'crop_h': crop_h, 'crop_w': crop_w},
        daemon=True,
    )
    loader.start()

    save_q: queue.Queue = queue.Queue(maxsize=32)
    saver = threading.Thread(
        target=_save_worker,
        args=(save_q, cfg['path_rois'], cfg['path_masks'], cfg['path_labels']),
        daemon=True,
    )
    saver.start()

    with tqdm(total=len(chunk), desc=f'Job {job_id} ({detector})') as pbar:
        while True:
            item = load_q.get()
            if item is None:
                break
            i, tensor, x0, y0 = item
            tensor = tensor.to(device)
            with torch.no_grad():
                pred = model([tensor])[0]
            boxes, masks, labels = predict_detection_bb(pred, threshold, box_dims, img_dims)
            if x0 != 0 or y0 != 0:
                boxes[:, [0, 2]] += x0
                boxes[:, [1, 3]] += y0
            save_q.put((i, boxes, masks, labels, data_dir))
            pbar.update(1)

    save_q.put(None)
    loader.join()
    saver.join()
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

    parser.add_argument('--load_threads',
                        dest='load_threads',
                        type=int,
                        default=4,
                        required=False,
                        help='Number of parallel frame loader threads (default: 4)')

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

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
