#!/usr/bin/env python3
"""
@name: prepare_hatch_classifier_data.py
@description:
    Extract 80x80 ROI crops from Mask R-CNN annotation data for training
    the hatch classifier.  For each annotated embryo instance, a fixed
    80x80 crop centred on the bounding-box centre is extracted from the
    corresponding full-frame image and saved alongside a binary label
    (0=unhatched, 1=hatching).

    Reads from <data_dir>/train_x/ + <data_dir>/train_y/ and
    <data_dir>/test_x/ + <data_dir>/test_y/.

    Annotation JSON format (per file):
        {"boxes": [[x1,y1,x2,y2], ...], "labels": [1|2, ...], "masks": [...]}
    Labels: 1 = unhatched, 2 = hatching.

Usage
-----
    python prepare_hatch_classifier_data.py \\
        --data_dir /path/to/embryo_maskrcnn \\
        --out_dir  /path/to/hatch_classifier \\
        --roi_size 80

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _crop_padded(
    img_padded: np.ndarray,
    cx: int,
    cy: int,
    half: int,
) -> np.ndarray:
    """Extract a square crop from a pre-padded image.

    Parameters
    ----------
    img_padded : np.ndarray, shape (H+2*half, W+2*half)
        Full image already padded by *half* pixels on each side.
    cx : int
        Crop centre x (column) in the *original* (unpadded) image.
    cy : int
        Crop centre y (row) in the *original* (unpadded) image.
    half : int
        Half the crop side length.

    Returns
    -------
    np.ndarray, shape (2*half, 2*half), dtype matches img_padded
        Cropped region.
    """
    cy_p = cy + half
    cx_p = cx + half
    return img_padded[cy_p - half: cy_p + half, cx_p - half: cx_p + half]


def _count_instances(ann_files: list[Path], img_dir: Path) -> int:
    """Count total annotated instances that have a matching image file.

    Parameters
    ----------
    ann_files : list[Path]
        Sorted list of annotation JSON paths.
    img_dir : Path
        Directory containing matching ``.npy`` images.

    Returns
    -------
    int
        Total number of bounding-box instances across all valid files.
    """
    total = 0
    for ann_path in ann_files:
        img_path = img_dir / ann_path.stem.replace('ann_', 'img_') + '.npy'
        if not img_path.exists():
            continue
        with open(ann_path) as fh:
            ann = json.load(fh)
        total += len(ann.get('boxes', []))
    return total


def extract_crops(
    img_dir: Path,
    ann_dir: Path,
    roi_size: int,
    crops_path: Path,
    labels_path: Path,
) -> tuple[int, int]:
    """Extract ROI crops and binary labels, writing directly to disk.

    Uses memory-mapped output arrays so no large in-memory accumulation
    occurs.  Each full-frame image is padded once, then all crops for that
    frame are sliced from the padded array.

    Parameters
    ----------
    img_dir : Path
        Directory containing full-frame ``.npy`` images.
    ann_dir : Path
        Directory containing JSON annotation files.
    roi_size : int
        Side length of each square crop in pixels.
    crops_path : Path
        Destination ``.npy`` file for crops (written via memmap).
    labels_path : Path
        Destination ``.npy`` file for labels (written via memmap).

    Returns
    -------
    n_total : int
        Total number of instances written.
    n_hatch : int
        Number of hatching instances (label == 1).
    """
    ann_files = sorted(ann_dir.glob('ann_*.json'))
    half = roi_size // 2

    # First pass: count so we can pre-allocate without holding data in RAM.
    n_total = 0
    valid: list[tuple[Path, Path, dict]] = []
    for ann_path in ann_files:
        img_path = img_dir / (ann_path.stem.replace('ann_', 'img_') + '.npy')
        if not img_path.exists():
            continue
        with open(ann_path) as fh:
            ann = json.load(fh)
        if ann.get('boxes'):
            valid.append((img_path, ann_path, ann))
            n_total += len(ann['boxes'])

    if n_total == 0:
        return 0, 0

    # Pre-allocate memory-mapped output arrays on disk.
    crops_mm = np.lib.format.open_memmap(
        str(crops_path), mode='w+', dtype=np.uint8,
        shape=(n_total, roi_size, roi_size),
    )
    labels_mm = np.lib.format.open_memmap(
        str(labels_path), mode='w+', dtype=np.uint8,
        shape=(n_total,),
    )

    idx = 0
    for img_path, _, ann in tqdm(valid, desc=f'Extracting from {ann_dir.name}'):
        image = np.load(str(img_path))
        img_padded = np.pad(image, pad_width=half, mode='edge')

        for box, label in zip(ann['boxes'], ann['labels']):
            x1, y1, x2, y2 = box
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            crops_mm[idx] = _crop_padded(img_padded, cx, cy, half)
            labels_mm[idx] = int(label) - 1  # remap 1→0, 2→1
            idx += 1

        del img_padded  # release padded copy immediately

    crops_mm.flush()
    labels_mm.flush()

    n_hatch = int((labels_mm == 1).sum())
    return n_total, n_hatch


def main(data_dir: str, out_dir: str, roi_size: int) -> None:
    """Extract crops from train and test splits and save to *out_dir*.

    Parameters
    ----------
    data_dir : str
        Root directory containing train_x/, train_y/, test_x/, test_y/.
    out_dir : str
        Output directory; created if absent.
    roi_size : int
        Side length of square crops in pixels.
    """
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for split in ('train', 'test'):
        img_dir = data_path / f'{split}_x'
        ann_dir = data_path / f'{split}_y'
        if not img_dir.exists() or not ann_dir.exists():
            print(f'Skipping {split}: directories not found')
            continue

        crops_path = out_path / f'{split}_crops.npy'
        labels_path = out_path / f'{split}_labels.npy'
        n_total, n_hatch = extract_crops(img_dir, ann_dir, roi_size, crops_path, labels_path)

        if n_total:
            print(
                f'{split}: {n_total} instances, '
                f'{n_hatch} hatching ({100*n_hatch/n_total:.1f}%), '
                f'crops shape ({n_total}, {roi_size}, {roi_size})'
            )

    print(f'Saved to {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True,
                        help='Root dir with train_x/, train_y/, test_x/, test_y/')
    parser.add_argument('--out_dir', required=True,
                        help='Output directory for crops/labels .npy files')
    parser.add_argument('--roi_size', type=int, default=80,
                        help='Square crop side length in pixels (default: 80)')
    args = parser.parse_args()
    main(args.data_dir, args.out_dir, args.roi_size)
