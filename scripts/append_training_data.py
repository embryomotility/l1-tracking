#!/usr/bin/env python3
"""
@name: append_training_data.py
@description:
    Append manually corrected frames from a dataset to an existing Mask R-CNN
    training repository, without touching samples already present.

    The repository is the union of all corrected data across datasets; each
    retrain uses everything in it.  This script is the preferred way to add
    new samples after initializing the repository with prepare_training_json.py.

    Provenance is tracked in ``manifest.csv`` at the repository root:

        idx, source_dataset, source_frame, split, corrected, date_added

    where ``idx`` matches the flat ``img_{:04d}.npy`` / ``ann_{:04d}.json``
    filenames.  The script is idempotent: (source_dataset, source_frame) pairs
    already in the manifest are silently skipped.

    Output
    ------
    Appends to:
        {out_dir}/train_x/img_{idx:04d}.npy
        {out_dir}/train_y/ann_{idx:04d}.json
        {out_dir}/test_x/img_{idx:04d}.npy
        {out_dir}/test_y/ann_{idx:04d}.json
        {out_dir}/manifest.csv

Usage
-----
    # Append specific corrected frames
    python scripts/append_training_data.py \\
        --data_dir  ~/data/scope_0_l1/n2/20260410/l1 \\
        --detector  embryo \\
        --out_dir   /mnt/data/embryomotility/training/embryo_maskrcnn \\
        --frames 0 5 12 47

    # Append all annotated frames (typically used after step 2 / step 7)
    python scripts/append_training_data.py \\
        --data_dir  ~/data/scope_0_l1/n2/20260410/l1 \\
        --detector  larva \\
        --out_dir   /mnt/data/embryomotility/training/larva_maskrcnn \\
        --all_frames \\
        [--test_fraction 0.2]   # whole dataset goes to one split

@author: Christopher Brittin
@date: 2026-04-20
"""

import sys
import argparse
import csv
import json
import random
from datetime import date
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipemanager.imgstruct import NDTiffGrid
from tracking import path_flagged_frames

_DETECTOR_SUBDIRS: dict[str, str] = {
    'embryo': 'embryo',
    'larva':  'larval',
}

_LABEL_REMAP: dict[str, dict[int, int] | None] = {
    'embryo': None,
    'larva':  {2: 1},
}

_MANIFEST_FIELDS = ('idx', 'source_dataset', 'source_frame', 'split',
                    'corrected', 'date_added')

_MANIFEST_NAME = 'manifest.csv'


def _load_manifest(out_dir: Path) -> tuple[list[dict], set[tuple[str, int]]]:
    """Load the manifest CSV, returning rows and a (dataset, frame) seen-set.

    If no manifest exists (e.g. repo was initialized by prepare_training_json.py
    before this script existed), scans existing image files to determine the
    next safe index and returns empty provenance rows so no collisions occur.

    Args:
        out_dir: Repository root directory.

    Returns:
        Tuple of (rows list, seen set of (source_dataset, source_frame) pairs).
    """
    manifest_path = out_dir / _MANIFEST_NAME
    rows: list[dict] = []
    seen: set[tuple[str, int]] = set()
    if manifest_path.exists():
        with open(manifest_path, newline='') as f:
            for row in csv.DictReader(f):
                rows.append(row)
                seen.add((row['source_dataset'], int(row['source_frame'])))
    else:
        # Infer next safe index from existing files so we never overwrite them.
        existing = list((out_dir / 'train_x').glob('img_*.npy')) + \
                   list((out_dir / 'test_x').glob('img_*.npy'))
        if existing:
            max_existing = max(int(p.stem.split('_')[1]) for p in existing)
            # Populate synthetic rows so next_idx calculation works correctly.
            rows = [{'idx': str(i)} for i in range(max_existing + 1)]
            print(
                f'No manifest found; inferred {max_existing + 1} existing '
                f'samples from files. New samples will start at index '
                f'{max_existing + 1}.'
            )
    return rows, seen


def _save_manifest(out_dir: Path, rows: list[dict]) -> None:
    """Write all manifest rows to ``manifest.csv``.

    Args:
        out_dir: Repository root directory.
        rows: All manifest rows (existing + new).
    """
    manifest_path = out_dir / _MANIFEST_NAME
    with open(manifest_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _discover_flagged_frames(data_dir: Path, ann_dir: Path) -> list[int]:
    """Return flagged frame indices that also have an annotation file in *ann_dir*.

    Args:
        data_dir: Root of the annotated acquisition (contains ``processing/``).
        ann_dir: Directory containing ``masks_{idx:04d}.json`` annotation files.

    Returns:
        Sorted list of integer frame indices that are both flagged and annotated.

    Raises:
        FileNotFoundError: If ``flagged_frames.json`` does not exist.
    """
    fp = path_flagged_frames(str(data_dir))
    if not fp.exists():
        raise FileNotFoundError(f"No flagged_frames.json found at {fp}")
    with open(fp) as f:
        flagged: list[int] = json.load(f)
    return sorted(
        idx for idx in flagged
        if (ann_dir / f'masks_{idx:04d}.json').exists()
    )


def _discover_frames(ann_dir: Path) -> list[int]:
    """Return sorted frame indices from mask JSON filenames in *ann_dir*.

    Args:
        ann_dir: Directory containing ``masks_{idx:04d}.json`` files.

    Returns:
        Sorted list of integer frame indices.
    """
    from natsort import natsorted
    files = natsorted(ann_dir.glob('masks_*.json'))
    return [int(f.stem.split('_')[1]) for f in files]


def _load_annotation(
    ann_path: Path,
    label_remap: dict[int, int] | None,
) -> dict | None:
    """Load and optionally remap labels in a per-frame annotation JSON.

    Args:
        ann_path: Path to the ``masks_{idx:04d}.json`` annotation file.
        label_remap: Optional mapping from old label int to new label int.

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


def append(
    data_dir: str,
    detector: str,
    out_dir: str,
    frames: list[int] | None = None,
    all_frames: bool = False,
    flagged: bool = False,
    test_fraction: float = 0.2,
    corrected: bool = True,
    seed: int = 42,
) -> None:
    """Append corrected frames from *data_dir* to the training repository.

    Args:
        data_dir: Root of the annotated acquisition (contains ``bf_pointer``
            and ``processing/{embryo,larval}/``).
        detector: ``'embryo'`` or ``'larva'``.
        out_dir: Repository root (previously initialized by
            ``prepare_training_json.py``).
        frames: Explicit list of frame indices to append. Mutually exclusive
            with *all_frames* and *flagged*.
        all_frames: If ``True``, discover all annotated frames in the dataset.
        flagged: If ``True``, append only frames listed in
            ``flagged_frames.json`` that have also been annotated by
            ``add_detections.py``.
        test_fraction: Fraction of datasets assigned entirely to the test
            split (default 0.2).  All frames from one dataset go to the same
            split to prevent data leakage between nearly-identical frames.
        corrected: Whether these frames are manual corrections (default
            ``True``); set ``False`` when appending auto-detected frames.
        seed: Random seed used to assign the dataset to train/test split.
    """
    if detector not in _DETECTOR_SUBDIRS:
        raise ValueError(f"detector must be 'embryo' or 'larva', got {detector!r}")
    n_sources = sum([frames is not None, all_frames, flagged])
    if n_sources > 1:
        raise ValueError("Specify exactly one of --frames, --all_frames, or --flagged.")
    if n_sources == 0:
        raise ValueError("Specify one of --frames, --all_frames, or --flagged.")

    data_dir = Path(data_dir).resolve()
    out_dir = Path(out_dir)
    ann_dir = data_dir / 'processing' / _DETECTOR_SUBDIRS[detector] / 'masks'
    label_remap = _LABEL_REMAP[detector]

    for sub in ('train_x', 'train_y', 'test_x', 'test_y', 'model'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest_rows, seen = _load_manifest(out_dir)
    next_idx = max((int(r['idx']) for r in manifest_rows), default=-1) + 1

    if all_frames:
        frames = _discover_frames(ann_dir)
    elif flagged:
        frames = _discover_flagged_frames(data_dir, ann_dir)
        print(f"  {len(frames)} flagged+annotated frames found.")

    rng = random.Random(seed ^ hash(str(data_dir)))
    # For larva, split per-frame; for embryo, split per-dataset to avoid
    # leakage between nearly-identical consecutive frames.
    dataset_split: str | None = None
    if detector == 'embryo':
        dataset_split = 'test' if rng.random() < test_fraction else 'train'

    grid = NDTiffGrid(data_dir / 'bf_pointer')
    today = date.today().isoformat()
    dataset_key = str(data_dir)

    written = skipped_dup = skipped_empty = 0
    new_rows: list[dict] = []

    for frame_idx in tqdm(frames, desc=f'Appending {detector} frames'):
        if (dataset_key, frame_idx) in seen:
            skipped_dup += 1
            continue

        ann_path = ann_dir / f'masks_{frame_idx:04d}.json'
        ann = _load_annotation(ann_path, label_remap)
        if ann is None:
            skipped_empty += 1
            continue
        split = dataset_split if dataset_split is not None else (
            'test' if rng.random() < test_fraction else 'train'
        )
        x_dir = out_dir / f'{split}_x'
        y_dir = out_dir / f'{split}_y'
        tag = f'{next_idx:04d}'

        img = grid[frame_idx]
        np.save(str(x_dir / f'img_{tag}.npy'), img)
        with open(y_dir / f'ann_{tag}.json', 'w') as f:
            json.dump(ann, f)

        new_rows.append({
            'idx': next_idx,
            'source_dataset': dataset_key,
            'source_frame': frame_idx,
            'split': split,
            'corrected': corrected,
            'date_added': today,
        })
        seen.add((dataset_key, frame_idx))
        next_idx += 1
        written += 1

    _save_manifest(out_dir, manifest_rows + new_rows)

    print(
        f'\nDone. Added {written} samples '
        f'(skipped {skipped_dup} duplicates, {skipped_empty} empty).\n'
        f'Repository size: {len(manifest_rows) + written} total samples.'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--data_dir',
        required=True,
        help='Root of the annotated acquisition',
    )
    parser.add_argument(
        '--detector',
        required=True,
        choices=['embryo', 'larva'],
        help='Which detector to append data for',
    )
    parser.add_argument(
        '--out_dir',
        required=True,
        help='Training repository root (initialized by prepare_training_json.py)',
    )

    frame_group = parser.add_mutually_exclusive_group(required=True)
    frame_group.add_argument(
        '--frames',
        type=int,
        nargs='+',
        metavar='FRAME',
        help='Explicit frame indices to append',
    )
    frame_group.add_argument(
        '--all_frames',
        action='store_true',
        help='Append all annotated frames discovered in data_dir',
    )
    frame_group.add_argument(
        '--flagged',
        action='store_true',
        help=(
            'Append only frames listed in flagged_frames.json that have '
            'been corrected with add_detections.py'
        ),
    )

    parser.add_argument(
        '--test_fraction',
        type=float,
        default=0.2,
        help='Fraction of new frames assigned to test split (default: 0.2)',
    )
    parser.add_argument(
        '--not_corrected',
        action='store_true',
        help='Mark appended samples as auto-detected, not manually corrected',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for train/test assignment (default: 42)',
    )
    args = parser.parse_args()
    append(
        data_dir=args.data_dir,
        detector=args.detector,
        out_dir=args.out_dir,
        frames=args.frames,
        all_frames=args.all_frames,
        flagged=args.flagged,
        test_fraction=args.test_fraction,
        corrected=not args.not_corrected,
        seed=args.seed,
    )
