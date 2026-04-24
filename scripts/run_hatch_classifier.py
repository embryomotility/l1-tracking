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
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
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


# Per-worker NDTiffGrid cache — set by _worker_init, reused across all chunks
# handled by the same process so Dataset.as_array() is only called once per worker.
_WORKER_GRID: Optional[NDTiffGrid] = None


def _worker_init(image_path: str, overlap: int, background: Optional[np.ndarray]) -> None:
    """Pool initializer: open one NDTiffGrid per worker process and cache it globally."""
    global _WORKER_GRID
    _WORKER_GRID = NDTiffGrid(image_path, overlap=overlap, background=background)


def _worker_load_chunk(
    frame_indices: np.ndarray,
    centers: np.ndarray,
    roi_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Worker: load specific frames using the cached per-process NDTiffGrid.

    Parameters
    ----------
    frame_indices : np.ndarray, shape (K,)
        Global frame indices to load (may be non-contiguous).
    centers : np.ndarray, shape (N, 2)
    roi_size : int

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(frame_indices, crops)`` where *crops* has shape
        ``(K, N_embryos, roi_size, roi_size)``.
    """
    grid = _WORKER_GRID
    ov = grid.overlap
    half = roi_size // 2
    chunk_len = len(frame_indices)

    A_slice = grid._A[:, frame_indices, :, :]
    raw = (
        A_slice.compute(scheduler='threads')
        if hasattr(A_slice, 'compute')
        else np.asarray(A_slice)
    )
    # raw: (4, chunk_len, tile_H, tile_W)

    tile_H, tile_W = raw.shape[2], raw.shape[3]
    stitched = np.empty((chunk_len, tile_H * 2 - ov, tile_W * 2 - ov), dtype=raw.dtype)

    for is_odd, (c_tl, c_tr, c_bl, c_br) in [
        (False, (0, 3, 1, 2)),
        (True,  (3, 0, 2, 1)),
    ]:
        sel = np.where((frame_indices % 2) == int(is_odd))[0]
        if sel.size == 0:
            continue
        top = np.concatenate([raw[c_tl, sel], raw[c_tr, sel, :, ov:]], axis=2)
        bot = np.concatenate([raw[c_bl, sel, ov:], raw[c_br, sel, ov:, ov:]], axis=2)
        stitched[sel] = np.concatenate([top, bot], axis=1)

    if grid._background is not None:  # type: ignore[union-attr]
        stitched = np.clip(
            stitched.astype(np.float32) - grid._background[np.newaxis], 0, None,
        ).astype(stitched.dtype)

    flat = stitched.reshape(chunk_len, -1).astype(np.int32)
    mins = flat.min(axis=1)[:, None, None]
    maxs = flat.max(axis=1)[:, None, None]
    scales = 256.0 / (maxs - mins + 1).clip(1)
    frames_8bit = ((stitched.astype(np.int32) - mins) * scales).clip(0, 255).astype(np.uint8)

    frames_padded = np.pad(frames_8bit, [(0, 0), (half, half), (half, half)], mode='edge')
    n_embryos = len(centers)
    crops = np.empty((chunk_len, n_embryos, roi_size, roi_size), dtype=np.uint8)
    for e, (cx, cy) in enumerate(centers):
        cy_p, cx_p = int(cy) + half, int(cx) + half
        crops[:, e] = frames_padded[:, cy_p - half: cy_p + half,
                                        cx_p - half: cx_p + half]

    return frame_indices, crops


def _preload_crops(
    image_path: str | Path,
    overlap: int,
    background: Optional[np.ndarray],
    centers: np.ndarray,
    roi_size: int,
    frame_indices: np.ndarray,
    n_workers: int = 8,
    chunk_size: int = 100,
) -> np.ndarray:
    """Pre-load embryo crops for selected frames into RAM using parallel subprocesses.

    Each worker opens its own NDTiffGrid (independent NFS connection) and reads a
    disjoint subset of frames.  'spawn' start method is used to avoid inheriting CUDA
    or file-handle state from the parent.

    Parameters
    ----------
    image_path : str or Path
        Path passed directly to NDTiffGrid in each worker.
    overlap : int
    background : np.ndarray or None
    centers : np.ndarray, shape (N, 2)
    roi_size : int
    frame_indices : np.ndarray, shape (T,)
        Global frame indices to load (may be non-contiguous but must be sorted).
    n_workers : int
        Parallel reader processes (default 8).
    chunk_size : int
        Frames per submitted task (default 100).

    Returns
    -------
    np.ndarray, shape (T, N_embryos, roi_size, roi_size), dtype uint8
        Indexed by position in *frame_indices*, not by global frame number.
    """
    n_embryos = len(centers)
    T = len(frame_indices)
    crops_all = np.empty((T, n_embryos, roi_size, roi_size), dtype=np.uint8)
    image_path = str(image_path)

    # Chunk by position in frame_indices; workers receive the actual frame numbers.
    chunks = [
        (frame_indices[s: min(s + chunk_size, T)], s)
        for s in range(0, T, chunk_size)
    ]

    with tqdm(total=T, desc='Pre-loading crops') as pbar:
        if n_workers <= 1:
            # Single-process path: initialise the grid once then loop.
            _worker_init(image_path, overlap, background)
            for chunk_frames, pos_start in chunks:
                _, crops = _worker_load_chunk(chunk_frames, centers, roi_size)
                chunk_len = crops.shape[0]
                crops_all[pos_start: pos_start + chunk_len] = crops
                pbar.update(chunk_len)
        else:
            # Multi-process path: initializer runs once per worker process so
            # Dataset.as_array() is called 'n_workers' times, not once per chunk.
            ctx = mp.get_context('spawn')
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_worker_init,
                initargs=(image_path, overlap, background),
            ) as pool:
                futs = {
                    pool.submit(_worker_load_chunk, chunk_frames, centers, roi_size): pos_start
                    for chunk_frames, pos_start in chunks
                }
                for fut in as_completed(futs):
                    pos_start = futs[fut]
                    _, crops = fut.result()
                    chunk_len = crops.shape[0]
                    crops_all[pos_start: pos_start + chunk_len] = crops
                    pbar.update(chunk_len)

    return crops_all


def _classify_crops(
    crops: np.ndarray,
    model: nn.Module,
    device: torch.device,
    threshold: float,
    batch_size: int,
    n_embryos: int,
    roi_size: int,
    desc: str = 'Classifying',
) -> np.ndarray:
    """Run the hatch classifier on pre-loaded crops.

    Parameters
    ----------
    crops : np.ndarray, shape (T, N_embryos, roi_size, roi_size)
    model : nn.Module
    device : torch.device
    threshold : float
        Softmax probability threshold for a hatching prediction.
    batch_size : int
        Crops per GPU forward pass.
    n_embryos : int
    roi_size : int
    desc : str
        tqdm progress bar label.

    Returns
    -------
    np.ndarray, shape (N_embryos, T), dtype uint8
        Per-embryo per-frame binary predictions (0=unhatched, 1=hatching).
    """
    T = crops.shape[0]
    all_preds = np.zeros((n_embryos, T), dtype=np.uint8)
    frames_per_batch = max(1, batch_size // max(n_embryos, 1))

    def _crops_to_tensor(c: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(c.astype(np.float32) / 255.0)
        return t.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()

    with torch.no_grad(), tqdm(total=T, desc=desc) as pbar:
        t_start = 0
        while t_start < T:
            t_end = min(t_start + frames_per_batch, T)
            chunk = crops[t_start:t_end].reshape(-1, roi_size, roi_size)
            batch = _crops_to_tensor(chunk).to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= threshold).astype(np.uint8)
            for i in range(t_end - t_start):
                all_preds[:, t_start + i] = preds[i * n_embryos: (i + 1) * n_embryos]
            pbar.update(t_end - t_start)
            t_start = t_end

    return all_preds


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
    n_workers: int = 8,
    stride: int = 5,
    logger=None,
    **kwargs,
) -> None:
    """Run per-frame hatch classification using coarse-to-fine frame sampling.

    Phase 1 classifies every *stride*-th frame for all embryos.  For each embryo
    whose first coarse positive is found, Phase 2 classifies a small dense window
    around that frame to locate the exact hatch onset.  With the default
    ``stride=min_run=5``, a valid run of ≥ *min_run* consecutive frames always
    contains at least one coarse sample, so no real hatch event is missed.

    Pass ``--stride 1`` to replicate the original full-scan behaviour.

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
    n_workers : int
        Parallel reader processes for pre-loading (default 8).
    stride : int
        Frame sampling interval for the coarse pass (default 5).  Must be
        ≤ *min_run* to guarantee no missed hatch event.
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

    if stride < 1:
        raise ValueError(f'stride must be >= 1, got {stride}')
    if stride > min_run:
        logger.warning(
            f'stride={stride} > min_run={min_run}: hatch events of length '
            f'exactly {min_run} may be missed'
        )

    bf_path = path_bf_pointer(data_dir)
    grid = NDTiffGrid(bf_path)
    n_frames = grid.sequence_size()
    logger.info(f'Total frames: {n_frames}')

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    logger.info(f'Using device: {device_str}')
    model = HatchClassifier(clf_path, device_str).to(device)
    try:
        model = torch.compile(model)
        logger.info('torch.compile applied to model')
    except Exception:
        pass

    # Phase 1: coarse I/O + inference — load only every stride-th frame.
    frame_indices_coarse = np.arange(0, n_frames, stride)
    logger.info(
        f'Coarse pass: {len(frame_indices_coarse)}/{n_frames} frames (stride={stride})'
    )
    crops_coarse = _preload_crops(
        bf_path, grid.overlap, grid._background, centers, roi_size,
        frame_indices=frame_indices_coarse, n_workers=n_workers,
    )
    preds_coarse = _classify_crops(
        crops_coarse, model, device, threshold, batch_size, n_embryos, roi_size,
        desc='Classifying (coarse)',
    )
    # preds_coarse: (n_embryos, n_coarse_frames)

    if stride == 1:
        # Full scan: coarse predictions are complete — no fine pass needed.
        hatch_frames = []
        for roi_id in range(n_embryos):
            cx, cy = int(centers[roi_id, 0]), int(centers[roi_id, 1])
            hatch_t = _find_consecutive_ones(preds_coarse[roi_id], min_run)
            hatch_frames.append({
                'roi_id': roi_id,
                'cx': cx,
                'cy': cy,
                'created_at_frame': 0,
                'hatching_at_frame': hatch_t,
            })
            status = f'frame {hatch_t}' if hatch_t >= 0 else 'not detected'
            logger.info(f'  Embryo {roi_id} ({cx},{cy}): hatch at {status}')
    else:
        # Phase 2: fine pass — dense window around each embryo's first coarse positive.
        # Lookback of 2×stride covers the gap where the run may have started just before
        # the first coarse positive.
        fine_windows: dict[int, tuple[int, int]] = {}
        for roi_id in range(n_embryos):
            first_pos = int(np.argmax(preds_coarse[roi_id]))
            if preds_coarse[roi_id, first_pos] == 0:
                continue
            t_c = int(frame_indices_coarse[first_pos])
            fine_windows[roi_id] = (
                max(0, t_c - 2 * stride),
                min(n_frames, t_c + stride + min_run),
            )

        preds_fine: Optional[np.ndarray] = None
        fine_pos_map: dict[int, int] = {}

        if fine_windows:
            all_fine_frames = np.array(sorted({
                t
                for t_start, t_end in fine_windows.values()
                for t in range(t_start, t_end)
            }))
            logger.info(
                f'Fine pass: {len(all_fine_frames)} frames '
                f'for {len(fine_windows)} embryos'
            )
            crops_fine = _preload_crops(
                bf_path, grid.overlap, grid._background, centers, roi_size,
                frame_indices=all_fine_frames,
                n_workers=min(n_workers, 2),
            )
            preds_fine = _classify_crops(
                crops_fine, model, device, threshold, batch_size, n_embryos, roi_size,
                desc='Classifying (fine)',
            )
            fine_pos_map = {int(f): i for i, f in enumerate(all_fine_frames)}

        hatch_frames = []
        for roi_id in range(n_embryos):
            cx, cy = int(centers[roi_id, 0]), int(centers[roi_id, 1])
            hatch_t = -1
            if roi_id in fine_windows and preds_fine is not None:
                t_start_fine, t_end_fine = fine_windows[roi_id]
                fine_positions = [fine_pos_map[t] for t in range(t_start_fine, t_end_fine)]
                embryo_preds = preds_fine[roi_id, fine_positions]
                local_t = _find_consecutive_ones(embryo_preds, min_run)
                hatch_t = (t_start_fine + local_t) if local_t >= 0 else -1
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
    parser.add_argument('--n_workers', type=int, default=8,
                        help='Parallel reader processes for pre-loading (default: 8). '
                             'Use 1 for local data to skip subprocess overhead.')
    parser.add_argument('--stride', type=int, default=5,
                        help='Frame sampling interval for coarse pass (default: 5). '
                             'Use 1 for full scan. Must be <= min_run to guarantee '
                             'no missed hatch event.')
    args = parser.parse_args()
    MODES[args.mode](**vars(args))
