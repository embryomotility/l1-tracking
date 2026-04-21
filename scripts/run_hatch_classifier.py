#!/usr/bin/env python3
"""
@name: run_hatch_classifier.py
@description:
    Per-frame hatch classification using fixed embryo ROIs from frame-0
    detection.  For each frame, each embryo's 80x80 crop is passed through a
    trained ResNet-18 binary classifier (0=unhatched, 1=hatching).
    Per-embryo hatch frames are found as the first run of >= min_run
    consecutive hatching predictions and written to hatch_frames.json.

    Requires:
      - <data_dir>/processing/embryo/rois_fixed.npy  (from detect_once)
      - <data_dir>/bf_pointer                         (NDTiff image grid)

Modes
-----
    run      : Classify all frames and write hatch_frames.json.
    validate : Load hatch_frames.json and save a contact sheet showing
               5 frames centred on each embryo's detected hatch frame to
               <data_dir>/validation/hatch_classification.png.

Usage
-----
    python run_hatch_classifier.py -m run \\
        -d <data_dir> --clf_path models/hatch_classifier.pth \\
        [--roi_size 80] [--threshold 0.5] [--min_run 5] [--batch_size 64]

    python run_hatch_classifier.py -m validate \\
        -d <data_dir> [--roi_size 80]

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from inspect import getmembers, isfunction
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms.functional as TF
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_embryo_rois_fixed, path_embryo_hatch_frames
from tracking.aux import path_bf_pointer, setup_logging
from pipemanager.imgstruct import NDTiffGrid


# ---------------------------------------------------------------------------
# Model (mirrors train_hatch_classifier.py)
# ---------------------------------------------------------------------------

class HatchClassifier(nn.Module):
    """ResNet-18 binary hatch classifier for inference.

    Parameters
    ----------
    weights_path : str or Path
        Path to saved state-dict (``.pth``).
    device : str
        Torch device string.
    """

    def __init__(self, weights_path: str | Path, device: str) -> None:
        super().__init__()
        backbone = tv_models.resnet18(weights=None)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.classifier = nn.Linear(512, 2)
        self.load_state_dict(torch.load(str(weights_path), map_location=device))
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 3, H, W)

        Returns
        -------
        torch.Tensor, shape (B, 2)
        """
        return self.classifier(self.features(x).flatten(1))


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _crop_center(
    image: np.ndarray,
    cx: int,
    cy: int,
    size: int,
) -> np.ndarray:
    """Extract a square crop of side *size* centred on *(cx, cy)*.

    Parameters
    ----------
    image : np.ndarray, shape (H, W), dtype uint8
    cx : int
    cy : int
    size : int

    Returns
    -------
    np.ndarray, shape (size, size), dtype uint8
    """
    half = size // 2
    pad = half
    img_padded = np.pad(image, pad_width=pad, mode='edge')
    cy_p, cx_p = cy + pad, cx + pad
    return img_padded[cy_p - half: cy_p + half, cx_p - half: cx_p + half]


def _crop_all_centers(
    image: np.ndarray,
    centers: np.ndarray,
    size: int,
) -> np.ndarray:
    """Extract crops for all centers from a single padded frame.

    Parameters
    ----------
    image : np.ndarray, shape (H, W), dtype uint8
    centers : np.ndarray, shape (N, 2), columns [cx, cy]
    size : int

    Returns
    -------
    np.ndarray, shape (N, size, size), dtype uint8
    """
    half = size // 2
    img_padded = np.pad(image, pad_width=half, mode='edge')
    out = np.empty((len(centers), size, size), dtype=image.dtype)
    for i, (cx, cy) in enumerate(centers):
        cy_p, cx_p = int(cy) + half, int(cx) + half
        out[i] = img_padded[cy_p - half: cy_p + half, cx_p - half: cx_p + half]
    return out


def _find_consecutive_ones(
    predictions: np.ndarray,
    min_run: int,
) -> int:
    """Return the frame index of the first run of >= *min_run* consecutive 1s.

    Parameters
    ----------
    predictions : np.ndarray, shape (T,), dtype int
        Per-frame binary predictions (0=unhatched, 1=hatching).
    min_run : int
        Minimum run length required to call a hatch event.

    Returns
    -------
    int
        Frame index of the first hatch run, or -1 if no run found.
    """
    run_len = 0
    for t, val in enumerate(predictions):
        if val == 1:
            run_len += 1
            if run_len >= min_run:
                return t - run_len + 1
        else:
            run_len = 0
    return -1


def _boxes_to_centers(boxes: np.ndarray) -> np.ndarray:
    """Compute (cx, cy) centres from N×4 [x1,y1,x2,y2] boxes.

    Parameters
    ----------
    boxes : np.ndarray, shape (N, 4)

    Returns
    -------
    np.ndarray, shape (N, 2), dtype int
        ``[[cx0, cy0], [cx1, cy1], ...]``
    """
    cx = ((boxes[:, 0] + boxes[:, 2]) // 2).astype(int)
    cy = ((boxes[:, 1] + boxes[:, 3]) // 2).astype(int)
    return np.stack([cx, cy], axis=1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    data_dir: str,
    clf_path: str,
    roi_size: int = 80,
    threshold: float = 0.5,
    min_run: int = 5,
    batch_size: int = 64,
    logger=None,
    **kwargs,
) -> None:
    """Run per-frame hatch classification over all frames.

    Loads fixed ROIs from frame-0 detection, iterates over all frames in
    the BF image grid, classifies each embryo's crop, and writes
    hatch_frames.json with per-embryo hatch frame indices.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    clf_path : str
        Path to trained HatchClassifier weights (``.pth``).
    roi_size : int
        Side length of the square ROI crop in pixels (default 80).
    threshold : float
        Softmax probability threshold for hatching prediction (default 0.5).
    min_run : int
        Minimum consecutive hatching frames to call a hatch event (default 5).
    batch_size : int
        Number of crops to classify per forward pass (default 64).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'run-hatch-classifier')

    rois_fixed_path = path_embryo_rois_fixed(data_dir)
    if not rois_fixed_path.exists():
        raise FileNotFoundError(
            f'Fixed ROIs not found: {rois_fixed_path}. '
            'Run l1_detection.py -m detect_once first.'
        )
    boxes = np.load(str(rois_fixed_path))
    centers = _boxes_to_centers(boxes)
    n_embryos = len(boxes)
    logger.info(f'Loaded {n_embryos} fixed embryo ROIs from {rois_fixed_path}')

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    logger.info(f'Using device: {device_str}')
    model = HatchClassifier(clf_path, device_str).to(device)
    try:
        model = torch.compile(model)
        logger.info('torch.compile applied to model')
    except Exception:
        pass  # compile unavailable in this build

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()
    logger.info(f'Processing {n_frames} frames')

    # predictions[embryo_id][frame] = 0|1
    all_preds = np.zeros((n_embryos, n_frames), dtype=np.uint8)

    # Pack multiple frames per GPU call so the batch is large enough to saturate the GPU.
    frames_per_batch = max(1, batch_size // max(n_embryos, 1))
    # Keep this many frames prefetched; 8 workers load tiles in parallel (numpy releases GIL).
    PREFETCH = max(frames_per_batch * 4, 32)
    N_IO_WORKERS = 8

    def _frames_to_tensor(frames: list) -> torch.Tensor:
        """Stack crops from multiple frames into one (B*N, 3, H, W) tensor."""
        parts = []
        for frame in frames:
            crops = _crop_all_centers(frame, centers, roi_size)  # (N, H, W) uint8
            t = torch.from_numpy(crops.astype(np.float32) / 255.0)
            parts.append(t.unsqueeze(1).expand(-1, 3, -1, -1).contiguous())
        return torch.cat(parts, dim=0)

    with torch.no_grad(), ThreadPoolExecutor(max_workers=N_IO_WORKERS) as pool:
        # Sliding-window prefetch: keep PREFETCH futures in flight at all times.
        pending: deque = deque()
        next_submit = 0

        def _submit_up_to(limit: int) -> None:
            nonlocal next_submit
            while len(pending) < limit and next_submit < n_frames:
                pending.append((next_submit, pool.submit(grid.__getitem__, next_submit)))
                next_submit += 1

        _submit_up_to(PREFETCH)

        t_start = 0
        with tqdm(total=n_frames, desc='Classifying hatch') as pbar:
            while t_start < n_frames:
                t_end = min(t_start + frames_per_batch, n_frames)

                # Collect the next frames_per_batch frames (already prefetched).
                frames = []
                for _ in range(t_end - t_start):
                    _t, fut = pending.popleft()
                    frames.append(fut.result())
                    _submit_up_to(PREFETCH)  # refill window immediately

                batch = _frames_to_tensor(frames).to(device)
                logits = model(batch)
                probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                preds = (probs >= threshold).astype(np.uint8)

                for i, t in enumerate(range(t_start, t_end)):
                    all_preds[:, t] = preds[i * n_embryos: (i + 1) * n_embryos]

                pbar.update(t_end - t_start)
                t_start = t_end

    # Determine hatch frame per embryo
    hatch_frames = []
    for roi_id in range(n_embryos):
        cx, cy = int(centers[roi_id, 0]), int(centers[roi_id, 1])
        hatch_t = _find_consecutive_ones(all_preds[roi_id], min_run)
        hatch_frames.append({
            'roi_id': roi_id,
            'cx': cx,
            'cy': cy,
            'created_at_frame': 0,
            'hatching_at_frame': hatch_t,
        })
        status = f'frame {hatch_t}' if hatch_t >= 0 else 'not detected'
        logger.info(f'  Embryo {roi_id} ({cx},{cy}): hatch at {status}')

    out_path = path_embryo_hatch_frames(data_dir)
    with open(str(out_path), 'w') as fh:
        json.dump(hatch_frames, fh, indent=2)
    logger.info(f'Hatch frames written to {out_path}')


def validate(
    data_dir: str,
    roi_size: int = 80,
    logger=None,
    **kwargs,
) -> None:
    """Save a contact sheet of 5 frames centred on each embryo's hatch frame.

    For each embryo with a valid ``hatching_at_frame`` in ``hatch_frames.json``,
    five consecutive frames [hf-2, hf-1, hf, hf+1, hf+2] are shown as ROI crops.
    The detected hatch frame (centre column) is outlined in red.  Embryos with
    no detected hatch show the last 5 frames of the sequence, all outlined in
    red, with a "no hatch" label on the centre panel.  The figure is saved to
    ``<data_dir>/validation/hatch_classification.png``.

    Parameters
    ----------
    data_dir : str
        Root data directory.
    roi_size : int
        Side length of the square ROI crop in pixels (default 80).
    logger : logging.Logger, optional
        Logger instance; created automatically if not provided.
    """
    if logger is None:
        logger = setup_logging(data_dir, 'validate-hatch-classifier')

    hatch_path = path_embryo_hatch_frames(data_dir)
    rois_path = path_embryo_rois_fixed(data_dir)

    if not hatch_path.exists():
        raise FileNotFoundError(f'hatch_frames.json not found: {hatch_path}')
    if not rois_path.exists():
        raise FileNotFoundError(f'rois_fixed.npy not found: {rois_path}')

    with open(str(hatch_path)) as fh:
        hatch_list = json.load(fh)
    boxes = np.load(str(rois_path))
    centers = _boxes_to_centers(boxes)

    grid = NDTiffGrid(path_bf_pointer(data_dir))
    n_frames = grid.sequence_size()

    n_cols = 5
    half_win = n_cols // 2  # 2
    n_rows = len(hatch_list)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 1.5, n_rows * 1.5),
        squeeze=False,
    )

    for row, entry in enumerate(hatch_list):
        roi_id = entry['roi_id']
        hf = entry.get('hatching_at_frame')
        cx, cy = int(centers[roi_id, 0]), int(centers[roi_id, 1])

        valid_hatch = hf is not None and hf >= 0

        for col in range(n_cols):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if valid_hatch:
                frame_idx = int(hf) + (col - half_win)
            else:
                # Show last 5 frames of the sequence
                frame_idx = n_frames - n_cols + col

            frame_idx = max(0, min(n_frames - 1, frame_idx))
            frame = grid[frame_idx]
            crop = _crop_center(frame, cx, cy, roi_size)

            ax.imshow(crop, cmap='gray', vmin=0, vmax=255, aspect='equal')
            ax.set_title(f'f{frame_idx}', fontsize=6, pad=2)

            if valid_hatch and col == half_win:
                # Green border on the detected hatch frame
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor('green')
                    spine.set_linewidth(2)
            elif not valid_hatch:
                # Red border on all panels + "no hatch" label on centre
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor('red')
                    spine.set_linewidth(2)
                if col == half_win:
                    ax.text(0.5, 0.05, 'no hatch', color='red', fontsize=5,
                            ha='center', va='bottom', transform=ax.transAxes,
                            bbox=dict(facecolor='black', alpha=0.5, pad=1, edgecolor='none'))

        # Row label: embryo id on the leftmost panel
        axes[row, 0].set_ylabel(f'e{roi_id}', fontsize=7, rotation=0,
                                labelpad=18, va='center')

    fig.suptitle('Hatch classification — green border = detected hatch frame | red border = no hatch',
                 fontsize=8, y=1.01)
    plt.tight_layout()

    out_dir = Path(data_dir) / 'validation'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'hatch_classification.png'
    fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'Saved validation image to {out_path}')
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    MODES = {
        name: obj
        for name, obj in getmembers(sys.modules[__name__], isfunction)
        if not name.startswith('_')
    }

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-m', '--mode', choices=list(MODES.keys()), required=True,
                        help='Mode to run')
    parser.add_argument('-d', '--data_dir', required=True,
                        help='Root data directory')
    parser.add_argument('--clf_path', default=None,
                        help='Path to trained HatchClassifier weights (.pth) [run mode]')
    parser.add_argument('--roi_size', type=int, default=80,
                        help='ROI crop side length in pixels (default: 80)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Softmax probability threshold for hatching (default: 0.5)')
    parser.add_argument('--min_run', type=int, default=5,
                        help='Min consecutive hatching frames for hatch event (default: 5)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Crops per forward pass (default: 64)')
    args = parser.parse_args()
    MODES[args.mode](**vars(args))
