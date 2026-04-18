#!/usr/bin/env python3
"""
@name: prepare_training_json.py
@description:
    Assemble a Mask R-CNN training/test set from per-frame JSON/RLE annotations
    produced by the embryo and larval annotation viewers.

    Reads raw BF frames via NDTiffGrid (same preprocessing used at inference
    time, no background subtraction) and copies the existing per-frame
    {boxes, labels, masks} JSON annotation files into the flat directory
    layout expected by DPtrPath / objectdetector_maskrcnn.py.

    Output layout
    -------------
    {out_dir}/
      train_x/img_{idx:04d}.npy   -- uint8 (H, W) raw BF frame
      train_y/ann_{idx:04d}.json  -- {boxes, labels, masks} RLE annotation
      test_x/img_{idx:04d}.npy
      test_y/ann_{idx:04d}.json
      model/                      -- created empty for checkpoint writes
      frame_index.npy             -- sampled indices for reproducibility

    Label remapping
    ---------------
    embryo  -- labels kept as-is (1=unhatched, 2=hatching)
    larva   -- label 2 remapped to 1 (background=0, larva=1)

Usage
-----
    python scripts/prepare_training_json.py \\
        --data_dir  ~/bigd1/embryomotility/data/scope_0_l1/n2/20260410/l1 \\
        --detector  embryo \\
        --out_dir   /mnt/data/embryomotility/training/embryo_maskrcnn \\
        [--n_frames 400] [--seed 42]

@author: Christopher Brittin
@date: 2026-04-16
"""

import sys
import argparse
import json
from pathlib import Path

import numpy as np
from natsort import natsorted
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipemanager.imgstruct import NDTiffGrid

_DETECTOR_SUBDIRS = {
    'embryo': 'embryo',
    'larva':  'larval',
}

# For the larva detector the combined-pipeline label is 2; remap to 1.
_LABEL_REMAP = {
    'embryo': None,   # no remapping
    'larva':  {2: 1},
}


def _discover_frames(ann_dir: Path) -> list[int]:
    """Return sorted frame indices from mask JSON filenames in *ann_dir*.

    Args:
        ann_dir: Directory containing ``masks_{idx:04d}.json`` files.

    Returns:
        Sorted list of integer frame indices.
    """
    files = natsorted(ann_dir.glob('masks_*.json'))
    return [int(f.stem.split('_')[1]) for f in files]


def _load_annotation(
    ann_path: Path,
    label_remap: dict[int, int] | None,
) -> dict | None:
    """Load and optionally remap labels in a per-frame annotation JSON.

    Skips frames with no annotated instances.

    Args:
        ann_path: Path to the ``masks_{idx:04d}.json`` annotation file.
        label_remap: Optional mapping from old label int to new label int.
            When ``None`` labels are kept as-is.

    Returns:
        Annotation dict with keys ``boxes``, ``labels``, ``masks``, or
        ``None`` if the frame has no annotated instances.
    """
    with open(ann_path) as f:
        ann = json.load(f)

    if not ann.get('boxes'):
        return None

    if label_remap is not None:
        ann['labels'] = [label_remap.get(lbl, lbl) for lbl in ann['labels']]

    return ann


def prepare(
    data_dir: str,
    detector: str,
    out_dir: str,
    n_frames: int = 400,
    seed: int = 42,
) -> None:
    """Assemble training/test data and write to *out_dir*.

    Args:
        data_dir: Root of the annotated acquisition (contains ``bf_pointer``
            and ``processing/{embryo,larval}/``).
        detector: ``'embryo'`` or ``'larva'``.
        out_dir: Output directory. Sub-directories are created automatically.
        n_frames: Maximum number of frames to sample (default 400).
        seed: Random seed for the train/test split (default 42).
    """
    if detector not in _DETECTOR_SUBDIRS:
        raise ValueError(f"detector must be 'embryo' or 'larva', got {detector!r}")

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    ann_dir = data_dir / 'processing' / _DETECTOR_SUBDIRS[detector] / 'masks'
    label_remap = _LABEL_REMAP[detector]

    for sub in ('train_x', 'train_y', 'test_x', 'test_y', 'model'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    all_indices = _discover_frames(ann_dir)
    print(f'Found {len(all_indices)} annotated frames for {detector} detector.')

    rng = np.random.default_rng(seed)
    sampled = rng.choice(
        all_indices,
        size=min(n_frames, len(all_indices)),
        replace=False,
    )
    sampled = sorted(sampled.tolist())

    n_train = int(0.8 * len(sampled))
    train_indices = sampled[:n_train]
    test_indices = sampled[n_train:]
    print(f'Sampled {len(sampled)} frames → {len(train_indices)} train, '
          f'{len(test_indices)} test.')

    np.save(str(out_dir / 'frame_index.npy'), np.array(sampled))

    grid = NDTiffGrid(data_dir / 'bf_pointer')
    print(f'NDTiffGrid loaded: {grid.sequence_size()} frames, '
          f'shape {grid.array_shape()}')

    def _write_split(
        indices: list[int],
        x_dir: Path,
        y_dir: Path,
        split_name: str,
    ) -> None:
        skipped = 0
        written = 0
        for frame_idx in tqdm(indices, desc=f'Processing {split_name}'):
            ann_path = ann_dir / f'masks_{frame_idx:04d}.json'
            ann = _load_annotation(ann_path, label_remap)
            if ann is None:
                skipped += 1
                continue
            img = grid[frame_idx]   # uint8 (H, W)
            tag = f'{frame_idx:04d}'
            np.save(str(x_dir / f'img_{tag}.npy'), img)
            with open(y_dir / f'ann_{tag}.json', 'w') as f:
                json.dump(ann, f)
            written += 1
        print(f'  {split_name}: wrote {written}, skipped {skipped} (empty).')

    _write_split(train_indices, out_dir / 'train_x', out_dir / 'train_y', 'train')
    _write_split(test_indices,  out_dir / 'test_x',  out_dir / 'test_y',  'test')

    print(f'\nDone. Training data written to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--data_dir',
        required=True,
        help='Root of the annotated acquisition (contains bf_pointer and processing/)',
    )
    parser.add_argument(
        '--detector',
        required=True,
        choices=['embryo', 'larva'],
        help='Which detector to prepare data for',
    )
    parser.add_argument(
        '--out_dir',
        required=True,
        help='Output directory for training/test splits',
    )
    parser.add_argument(
        '--n_frames',
        type=int,
        default=400,
        help='Maximum frames to sample (default: 400)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for train/test split (default: 42)',
    )
    args = parser.parse_args()
    prepare(
        data_dir=args.data_dir,
        detector=args.detector,
        out_dir=args.out_dir,
        n_frames=args.n_frames,
        seed=args.seed,
    )
