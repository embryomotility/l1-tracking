#!/usr/bin/env python3
"""
@name: prepare_hatch_training_data.py
@description:
    Append hatch classifier training crops from one corrected dataset to a
    central training repository.  For each embryo whose hatch frame is known,
    a balanced window of frames before (label 0 = unhatched) and at/after
    (label 1 = hatching) the hatch event is sampled.  For each sampled frame a
    40×40 crop centred on the embryo ROI is extracted and stored.

    Reads from:
        <data_dir>/processing/embryo/rois_fixed.npy   — (N, 4) [x1,y1,x2,y2]
        <data_dir>/processing/embryo/hatch_frames.json — per-embryo hatch index
        <data_dir>/bf_pointer                           — NDTiff image grid

    Appends to <out_dir>:
        {train,test}_crops.npy    — (N, crop_size, crop_size) uint8
        {train,test}_labels.npy   — (N,) uint8  0=unhatched  1=hatching
        manifest.csv              — provenance  idx, source_dataset, roi_id,
                                                split, date_added

    Idempotent: (source_dataset, roi_id) pairs already in the manifest are
    skipped so re-running the same dataset is safe.

    Split assignment: all embryos in one dataset are assigned to the same
    split (train or test) via a seeded hash of the dataset path so the
    assignment is stable across re-runs.

Usage
-----
    python scripts/prepare_hatch_training_data.py \\
        --data_dir <dataset_root> \\
        --out_dir  $EMOTILITY_ROOT/training/l1/hatch_classifier \\
        [--window 50] [--crop_size 40] [--test_frac 0.15] [--seed 42]

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking import path_embryo_rois_fixed, path_embryo_hatch_frames
from tracking.aux import path_bf_pointer
from pipemanager.imgstruct import NDTiffGrid


_MANIFEST_NAME = 'manifest.csv'
_MANIFEST_FIELDS = ('idx', 'source_dataset', 'roi_id', 'split', 'date_added')


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def _load_manifest(out_dir: Path) -> tuple[list[dict], set[tuple[str, int]], int]:
    """Load manifest CSV; return (rows, seen_set, next_idx).

    Parameters
    ----------
    out_dir : Path
        Repository root directory.

    Returns
    -------
    rows : list[dict]
        All manifest rows.
    seen : set[tuple[str, int]]
        ``(source_dataset, roi_id)`` pairs already written.
    next_idx : int
        Next safe integer index for new samples.
    """
    manifest_path = out_dir / _MANIFEST_NAME
    rows: list[dict] = []
    seen: set[tuple[str, int]] = set()
    if manifest_path.exists():
        with open(manifest_path, newline='') as fh:
            for row in csv.DictReader(fh):
                rows.append(row)
                seen.add((row['source_dataset'], int(row['roi_id'])))
    next_idx = len(rows)
    return rows, seen, next_idx


def _append_manifest(out_dir: Path, new_rows: list[dict]) -> None:
    """Append new rows to manifest CSV, creating it with a header if needed.

    Parameters
    ----------
    out_dir : Path
    new_rows : list[dict]
        Each dict must contain all _MANIFEST_FIELDS keys.
    """
    manifest_path = out_dir / _MANIFEST_NAME
    write_header = not manifest_path.exists()
    with open(manifest_path, 'a', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=_MANIFEST_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)


# ---------------------------------------------------------------------------
# Crop extraction
# ---------------------------------------------------------------------------

def _crop_center(image: np.ndarray, cx: int, cy: int, size: int) -> np.ndarray:
    """Extract a square crop of side *size* centred on *(cx, cy)* with edge padding.

    Parameters
    ----------
    image : np.ndarray, shape (H, W), dtype uint8
    cx : int
        Crop centre column in image coordinates.
    cy : int
        Crop centre row in image coordinates.
    size : int
        Side length of the square crop.

    Returns
    -------
    np.ndarray, shape (size, size), dtype uint8
    """
    half = size // 2
    img_padded = np.pad(image, pad_width=half, mode='edge')
    cy_p, cx_p = cy + half, cx + half
    return img_padded[cy_p - half: cy_p + half, cx_p - half: cx_p + half]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def _sample_frame_indices(
    hatching_at_frame: int,
    n_frames: int,
    window: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly sample frames before and at/after *hatching_at_frame*.

    Parameters
    ----------
    hatching_at_frame : int
        Frame index where hatching was observed.
    n_frames : int
        Total number of frames in the sequence.
    window : int
        Maximum number of frames to sample from each class.
    rng : np.random.Generator

    Returns
    -------
    pre_frames : np.ndarray, shape (<=window,)
        Sampled frame indices labelled 0 (unhatched).
    post_frames : np.ndarray, shape (<=window,)
        Sampled frame indices labelled 1 (hatching).
    """
    pre_pool = np.arange(0, hatching_at_frame)
    post_pool = np.arange(hatching_at_frame, n_frames)

    pre_n = min(window, len(pre_pool))
    post_n = min(window, len(post_pool))

    pre_frames = rng.choice(pre_pool, size=pre_n, replace=False) if pre_n > 0 else np.array([], dtype=int)
    post_frames = rng.choice(post_pool, size=post_n, replace=False) if post_n > 0 else np.array([], dtype=int)

    return pre_frames, post_frames


def _assign_split(data_dir: str, test_frac: float, seed: int) -> str:
    """Assign an entire dataset to one split via a seeded hash.

    All embryos from the same dataset go to the same split to prevent
    data leakage between nearly-identical consecutive frames.

    Parameters
    ----------
    data_dir : str
    test_frac : float
        Probability that a new dataset is assigned to the test split.
    seed : int

    Returns
    -------
    str
        ``'train'`` or ``'test'``.
    """
    path_hash = int.from_bytes(
        abs(hash(str(Path(data_dir).resolve()))).__index__().to_bytes(8, 'little'),
        'little',
    )
    rng = np.random.default_rng(seed ^ (path_hash & 0xFFFFFFFF))
    return 'test' if rng.random() < test_frac else 'train'


def _load_split_array(out_dir: Path, split: str, name: str) -> np.ndarray | None:
    """Load an existing split numpy array, or return None if absent.

    Parameters
    ----------
    out_dir : Path
    split : str
        ``'train'`` or ``'test'``.
    name : str
        Suffix, e.g. ``'crops'`` or ``'labels'``.

    Returns
    -------
    np.ndarray or None
    """
    p = out_dir / f'{split}_{name}.npy'
    if p.exists():
        return np.load(str(p))
    return None


def main(
    data_dir: str,
    out_dir: str,
    window: int,
    crop_size: int,
    test_frac: float,
    seed: int,
) -> None:
    """Extract and append hatch training crops from one corrected dataset.

    Parameters
    ----------
    data_dir : str
        Root directory of a single corrected dataset.
    out_dir : str
        Central training repository for hatch classifier.
    window : int
        Maximum frames to sample per class per embryo.
    crop_size : int
        Side length of the square crop in pixels.
    test_frac : float
        Probability a new dataset is assigned to the test split.
    seed : int
        RNG seed used for both sampling and split assignment.
    """
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rois_path = path_embryo_rois_fixed(data_path)
    hatch_path = path_embryo_hatch_frames(data_path)

    if not rois_path.exists():
        raise FileNotFoundError(f'Fixed ROIs not found: {rois_path}')
    if not hatch_path.exists():
        raise FileNotFoundError(f'Hatch frames not found: {hatch_path}')

    boxes = np.load(str(rois_path))          # (N, 4)
    cx_arr = ((boxes[:, 0] + boxes[:, 2]) // 2).astype(int)
    cy_arr = ((boxes[:, 1] + boxes[:, 3]) // 2).astype(int)

    with open(hatch_path) as fh:
        hatch_list = json.load(fh)
    hatch_map: dict[int, int] = {
        entry['roi_id']: entry['hatching_at_frame']
        for entry in hatch_list
        if (entry.get('hatching_at_frame') or -1) >= 0
    }
    print(f'Loaded {len(hatch_list)} embryo entries; '
          f'{len(hatch_map)} have a valid hatching_at_frame.')
    if not hatch_map:
        print('Nothing to do: all hatching_at_frame values are null or -1. '
              'Run the hatch classifier (step 3) and correct annotations (step 4) first.')
        return

    grid = NDTiffGrid(path_bf_pointer(data_path))
    n_frames = grid.sequence_size()

    _, seen, _ = _load_manifest(out_path)
    dataset_key = str(data_path.resolve())
    n_already_seen = sum(1 for roi_id in hatch_map if (dataset_key, roi_id) in seen)
    if n_already_seen:
        print(f'{n_already_seen} embryo(s) already in manifest — will be skipped.')
    split = _assign_split(dataset_key, test_frac, seed)

    new_crops: list[np.ndarray] = []
    new_labels: list[int] = []
    new_manifest_rows: list[dict] = []

    rng = np.random.default_rng(seed)

    for roi_id in tqdm(range(len(boxes)), desc='Embryos'):
        if (dataset_key, roi_id) in seen:
            continue
        if roi_id not in hatch_map:
            continue  # no hatch annotation; skip

        hatching_at_frame = hatch_map[roi_id]
        cx, cy = int(cx_arr[roi_id]), int(cy_arr[roi_id])

        pre_frames, post_frames = _sample_frame_indices(
            hatching_at_frame, n_frames, window, rng
        )

        frame_cache: dict[int, np.ndarray] = {}

        def _get_frame(t: int) -> np.ndarray:
            if t not in frame_cache:
                frame_cache[t] = grid[t]
            return frame_cache[t]

        for t in pre_frames:
            new_crops.append(_crop_center(_get_frame(int(t)), cx, cy, crop_size))
            new_labels.append(0)

        for t in post_frames:
            new_crops.append(_crop_center(_get_frame(int(t)), cx, cy, crop_size))
            new_labels.append(1)

        new_manifest_rows.append({
            'idx': len(seen) + len(new_manifest_rows),
            'source_dataset': dataset_key,
            'roi_id': roi_id,
            'split': split,
            'date_added': date.today().isoformat(),
        })

    if not new_crops:
        print('No new samples to add.')
        return

    new_crops_arr = np.stack(new_crops, axis=0).astype(np.uint8)   # (M, H, W)
    new_labels_arr = np.array(new_labels, dtype=np.uint8)           # (M,)

    existing_crops = _load_split_array(out_path, split, 'crops')
    existing_labels = _load_split_array(out_path, split, 'labels')

    if existing_crops is not None:
        merged_crops = np.concatenate([existing_crops, new_crops_arr], axis=0)
        merged_labels = np.concatenate([existing_labels, new_labels_arr], axis=0)
    else:
        merged_crops = new_crops_arr
        merged_labels = new_labels_arr

    np.save(str(out_path / f'{split}_crops.npy'), merged_crops)
    np.save(str(out_path / f'{split}_labels.npy'), merged_labels)
    _append_manifest(out_path, new_manifest_rows)

    n_hatch = int((new_labels_arr == 1).sum())
    n_unhatch = int((new_labels_arr == 0).sum())
    print(
        f'Added {len(new_crops_arr)} crops to {split} split '
        f'({n_unhatch} unhatched, {n_hatch} hatching). '
        f'Repository now has {len(merged_crops)} {split} samples.'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--data_dir', required=True,
                        help='Root directory of one corrected dataset')
    parser.add_argument('--out_dir', required=True,
                        help='Central training repository for hatch classifier')
    parser.add_argument('--window', type=int, default=50,
                        help='Frames to sample per class per embryo (default: 50)')
    parser.add_argument('--crop_size', type=int, default=40,
                        help='Square crop side length in pixels (default: 40)')
    parser.add_argument('--test_frac', type=float, default=0.15,
                        help='Probability dataset goes to test split (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        window=args.window,
        crop_size=args.crop_size,
        test_frac=args.test_frac,
        seed=args.seed,
    )
