#!/usr/bin/env python3
"""
@name: l1_detection.py
@description: Runs L1 larva detection on bright-field microscopy NDTiff grid
data using a Mask R-CNN detector.  Iterates over all time points, produces
per-frame ROI boxes, binary masks, and class labels, and writes them as .npy
files under ``<data_dir>/processing/``.

The NDTiff image grid is read on-demand via the ``bf_pointer`` symlink in
*data_dir*.  A background image (mean of first frames) can be pre-computed
and passed via ``--background`` to avoid re-computing it on every run.

Modes
-----
detect          : Run detection over all frames and save rois/masks/labels.
validate        : Sample 4 frames and plot predicted boxes for visual QC.
parallel_detect : Run detection on a chunk of frames (job_id / num_jobs).

Usage
-----
    python l1_detection.py -m detect -d <data_dir> \\
        --model_path <path> --roi_x 80 --roi_y 80 [--background <bg.npy>]

    python l1_detection.py -m validate -d <data_dir>

Environment
-----------
Called by ``pipeline.sh -s detect_l1`` which pre-computes the background via
``load_image_data -m l1_background`` and passes it via ``--background``.

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import os
import argparse
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional
import logging

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
from torchvision import transforms as T

# Allow running from the repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_rois, path_masks_frame, path_labels_frame
from tracking.aux import path_bf_pointer, setup_logging
from tracking.detection import load_maskrcnn, predict_detection_bb, plot_boxes_on_image

# pipemanager provides the NDTiffGrid image handler
from pipemanager.imgstruct import NDTiffGrid


_NUM_CLASSES = 3       # background + embryo + larva
_NUM_BG_FRAMES = 100   # default frames averaged for background


def _load_background(
        data_dir: str,
        grid: NDTiffGrid,
        background: Optional[str],
        n_frames: int,
        logger: logging.Logger,
) -> Optional[np.ndarray]:
    """Return a background array, either loaded from *background* or computed.

    Parameters
    ----------
    data_dir : str
        Root data directory (unused when *background* is provided).
    grid : NDTiffGrid
        Loaded grid dataset (used for on-the-fly computation).
    background : str or None
        Path to a pre-computed ``.npy`` background file.  When ``None`` the
        background is computed from the first ``n_frames`` raw frames.
    n_frames : int
        Number of frames to average when computing the background on-the-fly.
    logger : logging.Logger
        Logger instance.

    Returns
    -------
    np.ndarray or None
        Background array with shape ``(H, W)``, or ``None`` if no background
        is available.
    """
    if background is not None:
        bg = np.load(background)
        logger.info(f'Loaded background from {background}')
        return bg.astype(np.float32)
    n = min(n_frames, grid.sequence_size())
    logger.info(f'Computing background from first {n} frames ...')
    stack = np.stack([grid._get_raw(i) for i in range(n)], axis=0)
    return stack.mean(axis=0).astype(np.float32)


def _build_grid(data_dir: str, background: Optional[np.ndarray]) -> NDTiffGrid:
    """Instantiate an NDTiffGrid from the data directory's bf_pointer.

    Parameters
    ----------
    data_dir : str
        Root data directory containing a ``bf_pointer`` file or symlink.
    background : np.ndarray or None
        Background array to pass to NDTiffGrid for per-frame subtraction.

    Returns
    -------
    NDTiffGrid
        Loaded grid dataset with background set.
    """
    image_path = path_bf_pointer(data_dir)
    return NDTiffGrid(image_path, background=background)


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


def detect(
        data_dir: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        threshold: float = 0.5,
        background: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run Mask R-CNN detection over all frames and save per-frame results.

    Reads the NDTiff grid via ``<data_dir>/bf_pointer``.  If *background* is
    provided (path to a pre-computed ``.npy`` file), it is loaded and applied;
    otherwise a background is estimated from the first ``_NUM_BG_FRAMES`` raw
    frames.

    For each frame the predicted boxes, masks, and labels are written to:

    * ``<data_dir>/processing/rois/rois_{idx:04d}.npy``
    * ``<data_dir>/processing/masks/masks_{idx:04d}.npy``
    * ``<data_dir>/processing/labels/labels_{idx:04d}.npy``

    Parameters
    ----------
    data_dir : str
        Root data directory.
    model_path : str
        Path to the Mask R-CNN checkpoint (``.pth``).
    roi_x : int
        ROI width in pixels.
    roi_y : int
        ROI height in pixels.
    threshold : float
        Detection confidence threshold (default 0.5).
    background : str, optional
        Path to a pre-computed background ``.npy`` file.
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'l1-detection')

    # Load grid without background first to compute/load background
    tmp_grid = NDTiffGrid(path_bf_pointer(data_dir))
    bg = _load_background(data_dir, tmp_grid, background, _NUM_BG_FRAMES, logger)

    grid = NDTiffGrid(path_bf_pointer(data_dir), background=bg)
    n_frames = grid.sequence_size()
    logger.info(f'Loaded NDTiffGrid: {n_frames} frames, shape {grid.array_shape()}')

    logger.info(f'Loading model: {model_path}')
    model = load_maskrcnn(model_path, num_classes=_NUM_CLASSES)

    box_dims = (roi_x, roi_y)
    img_dims = grid.array_shape()

    for i in tqdm(range(n_frames), desc='Detecting'):
        tensor = _to_tensor(grid[i])
        with torch.no_grad():
            pred = model([tensor])[0]
        boxes, masks, labels = predict_detection_bb(pred, threshold, box_dims, img_dims)

        np.save(str(path_rois(i, data_dir)), boxes)
        if masks is not None:
            np.save(str(path_masks_frame(i, data_dir)), masks)
        if labels is not None:
            np.save(str(path_labels_frame(i, data_dir)), labels)

    logger.info('Detection complete.')


def validate(
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Sample 4 frames and display predicted bounding boxes for visual QC.

    Loads saved rois and labels from ``<data_dir>/processing/`` for 4 randomly
    chosen frames and plots them on the corresponding images.  Requires that
    ``detect`` has already been run.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'l1-detection')

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()

    rdx = np.random.randint(0, n_frames, size=4)
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    for ax, idx in zip(axes.flatten(), rdx):
        rois_path = path_rois(idx, data_dir)
        labels_path = path_labels_frame(idx, data_dir)
        if not rois_path.exists():
            ax.set_title(f'Frame {idx}: no detections saved')
            continue
        boxes = np.load(str(rois_path))
        labels = np.load(str(labels_path)) - 1 if labels_path.exists() else None
        plot_boxes_on_image(boxes, grid[idx], ax=ax, color=['r', 'b'], labels=labels)
        ax.set_title(f'Frame {idx}')

    plt.tight_layout()
    plt.show()
    logger.info('Validation plot displayed.')


def parallel_detect(
        data_dir: str,
        model_path: str,
        roi_x: int,
        roi_y: int,
        threshold: float = 0.5,
        background: Optional[str] = None,
        job_id: int = 0,
        num_jobs: int = 1,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Run detection on a chunk of frames identified by *job_id* / *num_jobs*.

    Splits the full frame range into *num_jobs* chunks and processes only
    chunk *job_id* (0-indexed).  Intended for parallel execution across
    multiple processes or cluster jobs.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    model_path : str
        Path to the Mask R-CNN checkpoint.
    roi_x : int
        ROI width in pixels.
    roi_y : int
        ROI height in pixels.
    threshold : float
        Detection confidence threshold (default 0.5).
    background : str, optional
        Path to a pre-computed background ``.npy`` file.
    job_id : int
        0-indexed chunk index (default 0).
    num_jobs : int
        Total number of chunks (default 1).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, f'l1-detection-{job_id}')

    tmp_grid = NDTiffGrid(path_bf_pointer(data_dir))
    bg = _load_background(data_dir, tmp_grid, background, _NUM_BG_FRAMES, logger)
    grid = NDTiffGrid(path_bf_pointer(data_dir), background=bg)

    n_frames = grid.sequence_size()
    all_indices = list(range(n_frames))
    k, m = divmod(n_frames, num_jobs)
    chunks = [
        all_indices[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]
        for i in range(num_jobs)
    ]
    chunk = chunks[job_id]

    logger.info(f'Job {job_id}/{num_jobs}: processing {len(chunk)} frames')

    model = load_maskrcnn(model_path, num_classes=_NUM_CLASSES)
    box_dims = (roi_x, roi_y)
    img_dims = grid.array_shape()

    for i in tqdm(chunk, desc=f'Job {job_id}'):
        tensor = _to_tensor(grid[i])
        with torch.no_grad():
            pred = model([tensor])[0]
        boxes, masks, labels = predict_detection_bb(pred, threshold, box_dims, img_dims)

        np.save(str(path_rois(i, data_dir)), boxes)
        if masks is not None:
            np.save(str(path_masks_frame(i, data_dir)), masks)
        if labels is not None:
            np.save(str(path_labels_frame(i, data_dir)), labels)

    logger.info(f'Job {job_id} complete.')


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

    parser.add_argument('--model_path',
                        dest='model_path',
                        default=None,
                        required=False,
                        help='Path to Mask R-CNN checkpoint (required for detect)')

    parser.add_argument('--roi_x',
                        dest='roi_x',
                        type=int,
                        default=80,
                        required=False,
                        help='ROI width in pixels (default: 80)')

    parser.add_argument('--roi_y',
                        dest='roi_y',
                        type=int,
                        default=80,
                        required=False,
                        help='ROI height in pixels (default: 80)')

    parser.add_argument('--threshold',
                        dest='threshold',
                        type=float,
                        default=0.5,
                        required=False,
                        help='Detection confidence threshold (default: 0.5)')

    parser.add_argument('--background',
                        dest='background',
                        default=None,
                        required=False,
                        help='Path to pre-computed background .npy file (optional)')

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

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
