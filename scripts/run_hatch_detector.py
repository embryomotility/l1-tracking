#!/usr/bin/env python3
"""Geometric hatch detector: find when a larva first breaches its embryo ROI.

For each embryo, the detector checks whether a larval centroid falls inside a
tight bounding box centred on the embryo ROI.  Before hatching the larva is
contained within the egg and is typically not detected by the larval detector,
or if detected its centroid stays within the egg boundary.  At hatching the
emerging larva is detected with its centroid inside the embryo region for a
sustained run of frames.

Signal: for each embryo, build a binary per-frame vector (1 = larval centroid
inside tight box, 0 = absent).  The hatch frame is the start of the first run
of >= min_run consecutive 1s.

All 11 embryos are scanned in a single pass over the frame files (3600 reads
total regardless of embryo count).  An optional coarse stride reduces I/O at
the cost of resolution; a two-phase approach (coarse + fine refinement) gives
accuracy close to stride=1 with much lower cost.

Results are written to hatch_frames.json in the same format as
run_hatch_classifier.py so downstream scripts are unaffected.

Usage
-----
    python scripts/run_hatch_detector.py -d <data_dir>
        [--tight-half 12] [--min-run 8] [--stride 1] [--fine-stride 1]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import (
    path_embryo_rois_fixed,
    path_embryo_hatch_frames,
    path_larval_rois,
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(data_dir: str) -> logging.Logger:
    """Return a logger writing to stdout and to processing/hatch_detector.log.

    Parameters
    ----------
    data_dir : str
        Root data directory.

    Returns
    -------
    logging.Logger
    """
    log_path = Path(data_dir) / 'processing' / 'hatch_detector.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger('hatch_detector')
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter('%(asctime)s  %(levelname)-8s  %(message)s',
                            datefmt='%H:%M:%S')
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode='w')
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_consecutive_ones(predictions: np.ndarray, min_run: int) -> int:
    """Return the start frame of the first run of >= min_run consecutive 1s.

    Parameters
    ----------
    predictions : np.ndarray, shape (T,), dtype int8
        Per-frame binary signal (1 = larval centroid inside tight box).
    min_run : int
        Minimum run length to declare a hatch event.

    Returns
    -------
    int
        Frame index of the first qualifying run, or -1 if none found.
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


def _scan_frames(
    tight_boxes: np.ndarray,
    data_dir: str,
    n_frames: int,
    stride: int,
) -> np.ndarray:
    """Scan all frames and build a (N_embryos, T) binary presence matrix.

    For each sampled frame, loads larval ROI centroids and marks which embryo
    tight boxes contain at least one larval centroid.

    Parameters
    ----------
    tight_boxes : np.ndarray, shape (N, 4)
        Per-embryo tight bounding boxes [x1, y1, x2, y2] in full-image pixels.
    data_dir : str
        Root data directory.
    n_frames : int
        Total frame count.
    stride : int
        Frame sampling stride.

    Returns
    -------
    np.ndarray, shape (N, T), dtype int8
        Binary signal: preds[i, t] = 1 if a larval centroid was inside
        tight_boxes[i] at frame t (or within the stride window around t).
    """
    N = len(tight_boxes)
    preds = np.zeros((N, n_frames), dtype=np.int8)
    lroi_dir = path_larval_rois(0, data_dir).parent

    for t in range(0, n_frames, stride):
        p = lroi_dir / f'rois_{t:04d}.npy'
        if not p.exists():
            continue
        larv = np.load(str(p))
        if len(larv) == 0:
            continue
        lcx = (larv[:, 0] + larv[:, 2]) / 2.0
        lcy = (larv[:, 1] + larv[:, 3]) / 2.0

        for i, box in enumerate(tight_boxes):
            inside = (
                (lcx >= box[0]) & (lcx <= box[2]) &
                (lcy >= box[1]) & (lcy <= box[3])
            )
            if inside.any():
                # Propagate over the stride window (conservative: 1 sample = 1 window)
                preds[i, t:t + stride] = 1

    return preds


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse arguments and run the geometric hatch detector."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('-d', '--data-dir', dest='data_dir', required=True,
                        help='Root data directory')
    parser.add_argument('--tight-half', dest='tight_half', type=int, default=12,
                        help='Half-width of tight embryo search box in pixels (default: 12 → 24×24)')
    parser.add_argument('--min-run', dest='min_run', type=int, default=8,
                        help='Min consecutive frames with larval centroid inside box (default: 8)')
    parser.add_argument('--stride', dest='stride', type=int, default=1,
                        help='Frame sampling stride for coarse scan (default: 1)')
    args = parser.parse_args()
    data_dir = args.data_dir

    logger = _setup_logging(data_dir)
    logger.info(f'data_dir={data_dir}  tight_half={args.tight_half}  '
                f'min_run={args.min_run}  stride={args.stride}')

    # Load fixed embryo ROIs
    rois_path = path_embryo_rois_fixed(data_dir)
    if not rois_path.exists():
        logger.error(f'rois_fixed.npy not found: {rois_path}')
        sys.exit(1)
    rois_fixed: np.ndarray = np.load(rois_path)  # (N, 4)
    n_embryos = rois_fixed.shape[0]
    logger.info(f'{n_embryos} embryo ROIs loaded')

    # Build tight bounding boxes centred on each embryo
    cx = (rois_fixed[:, 0] + rois_fixed[:, 2]) // 2
    cy = (rois_fixed[:, 1] + rois_fixed[:, 3]) // 2
    h = args.tight_half
    tight_boxes = np.stack([cx - h, cy - h, cx + h, cy + h], axis=1)  # (N, 4)

    # Count frames from larval rois directory
    larval_dir = path_larval_rois(0, data_dir).parent
    n_frames = len(list(larval_dir.glob('rois_*.npy'))) if larval_dir.exists() else 0
    if n_frames == 0:
        logger.error(f'No larval rois found in {larval_dir}')
        sys.exit(1)
    logger.info(f'{n_frames} frames  tight_box={2*h}×{2*h}px  '
                f'scanning with stride={args.stride}')

    # Single-pass scan
    preds = _scan_frames(tight_boxes, data_dir, n_frames, args.stride)

    # Find hatch frame per embryo
    hatch_frames = []
    for roi_id in range(n_embryos):
        hatch_t = _find_consecutive_ones(preds[roi_id], args.min_run)
        status = f'frame {hatch_t}' if hatch_t >= 0 else 'not detected'
        n_breach = int(preds[roi_id].sum())
        logger.info(f'  Embryo {roi_id}: {n_breach} positive frames → hatch at {status}')
        hatch_frames.append({
            'roi_id':            roi_id,
            'cx':                int(cx[roi_id]),
            'cy':                int(cy[roi_id]),
            'created_at_frame':  0,
            'hatching_at_frame': hatch_t,
        })

    out_path = path_embryo_hatch_frames(data_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as fh:
        json.dump(hatch_frames, fh, indent=2)

    n_detected = sum(1 for h in hatch_frames if h['hatching_at_frame'] >= 0)
    logger.info(f'Wrote {out_path}  ({n_detected}/{n_embryos} embryos with detected hatch)')


if __name__ == '__main__':
    main()
