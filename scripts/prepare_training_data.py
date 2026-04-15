#!/usr/bin/env python3
"""
@name: prepare_training_data.py
@description:
    Extract a Mask R-CNN training/test set from a fully-annotated archive of
    L1 motility data.

    Reads BF frames via the NDTiffGrid image handler (same preprocessing path
    used at inference time) and the legacy per-frame .npy annotations stored
    under <archive_dir>/processing/{rois,masks,labels}/.

    Each output sample is a pair of files:
      x/<split>/img_{idx:04d}.npy   — uint8 (H, W) grayscale BF frame
      y/<split>/ann_{idx:04d}.npz   — roi (N,4) XYXY, mask (H,W) instance IDs,
                                      label (N,) all-1s (larva only, 2-class model)

    Only instances with archive label == 2 (larva) are kept; their labels are
    remapped to 1 to match the 2-class model used in l1_detection.py.

Usage
-----
    python scripts/prepare_training_data.py \\
        --archive_dir /mnt/data/embryomotility/data/archive/l1motility_20250618/l1 \\
        --out_dir     /mnt/data/embryomotility/training/l1_maskrcnn \\
        [--n_frames 400] [--seed 42]

@author: Christopher Brittin
@date:
"""

import sys
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
from natsort import natsorted
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipemanager.imgstruct import NDTiffGrid

_LARVA_LABEL = 2   # archive label for L1 larvae
_TRAIN_LABEL = 1   # remapped label for 2-class model (background=0, larva=1)


def _discover_frame_indices(archive_dir: Path) -> list[int]:
    """Return sorted list of frame indices from the rois/ subdirectory.

    Parameters
    ----------
    archive_dir : Path
        Root of the archive dataset (e.g. ``.../l1motility_20250618/l1``).

    Returns
    -------
    list[int]
        Sorted frame indices inferred from ``rois_<idx>.npy`` filenames.
    """
    rois_dir = archive_dir / 'processing' / 'rois'
    files = natsorted(rois_dir.glob('rois_*.npy'))
    indices = [int(f.stem.split('_')[1]) for f in files]
    return indices


def _load_annotations(
        archive_dir: Path,
        frame_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load rois, masks, and labels for a single frame from legacy .npy files.

    Parameters
    ----------
    archive_dir : Path
        Root of the archive dataset.
    frame_idx : int
        Frame index (matches the integer in the filename, not zero-padded).

    Returns
    -------
    rois : np.ndarray, shape (N, 4), int64
        Bounding boxes in XYXY pixel coordinates.
    masks : np.ndarray, shape (N, H, W), uint8
        Per-instance binary masks at full image resolution.
    labels : np.ndarray, shape (N,), int64
        Per-instance class labels (1=embryo, 2=larva).
    """
    proc = archive_dir / 'processing'
    rois = np.load(str(proc / 'rois' / f'rois_{frame_idx}.npy'))
    masks = np.load(str(proc / 'masks' / f'masks_{frame_idx}.npy'))
    labels = np.load(str(proc / 'labels' / f'labels_{frame_idx}.npy'))
    return rois, masks, labels


def _build_instance_map(binary_masks: np.ndarray) -> np.ndarray:
    """Convert a stack of binary masks into a single instance-ID map.

    Parameters
    ----------
    binary_masks : np.ndarray, shape (N, H, W), uint8
        Per-instance binary masks; non-zero pixels are foreground.

    Returns
    -------
    np.ndarray, shape (H, W), uint8
        Each pixel holds the 1-based instance index (0 = background).
        Later instances overwrite earlier ones at overlapping pixels.
    """
    _, h, w = binary_masks.shape
    instance_map = np.zeros((h, w), dtype=np.uint8)
    for i, mask in enumerate(binary_masks):
        instance_map[mask > 0] = i + 1
    return instance_map


def _process_frame(
        grid: NDTiffGrid,
        archive_dir: Path,
        frame_idx: int,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load and filter one frame's image and annotations.

    Keeps only larva instances (archive label == 2).  Returns ``None`` when
    no larva instances are present after filtering.

    Parameters
    ----------
    grid : NDTiffGrid
        Loaded NDTiff image grid.
    archive_dir : Path
        Root of the archive dataset.
    frame_idx : int
        Frame index.

    Returns
    -------
    img : np.ndarray, shape (H, W), uint8
    kept_rois : np.ndarray, shape (M, 4), int64
    instance_map : np.ndarray, shape (H, W), uint8
    kept_labels : np.ndarray, shape (M,), int64
        All values are ``_TRAIN_LABEL`` (1).
    or ``None`` if no larvae found.
    """
    img = grid[frame_idx]  # uint8 (H, W)

    rois, masks, labels = _load_annotations(archive_dir, frame_idx)

    # Align arrays to the minimum shared instance count (archive artefact)
    n = min(len(rois), masks.shape[0], len(labels))
    rois, masks, labels = rois[:n], masks[:n], labels[:n]

    keep = labels == _LARVA_LABEL
    if not np.any(keep):
        return None

    kept_rois = rois[keep].astype(np.int64)
    kept_masks = masks[keep]
    kept_labels = np.full(int(keep.sum()), _TRAIN_LABEL, dtype=np.int64)

    instance_map = _build_instance_map(kept_masks)
    return img, kept_rois, instance_map, kept_labels


def _compute_background(grid: NDTiffGrid, n_bg_frames: int = 100) -> np.ndarray:
    """Compute a background image by averaging raw frames.

    Parameters
    ----------
    grid : NDTiffGrid
        Raw (no-background) grid to sample from.
    n_bg_frames : int
        Number of frames to average (default 100).

    Returns
    -------
    np.ndarray
        Float32 background array with shape ``(H, W)``.
    """
    total = grid.sequence_size()
    start = total - total // 3
    pool = list(range(start, total))
    n = min(n_bg_frames, len(pool))
    indices = sorted(np.random.choice(pool, size=n, replace=False).tolist())
    print(f'  Computing background from {n} frames sampled from last third ({start}–{total - 1}) ...')
    stack = np.stack([grid._get_raw(i) for i in indices], axis=0)
    return stack.mean(axis=0).astype(np.float32)


def prepare(
        archive_dir: str,
        out_dir: str,
        n_frames: int = 400,
        seed: int = 42,
        n_bg_frames: int = 100,
) -> None:
    """Extract training/test data from the archive and write to *out_dir*.

    Images are background-subtracted before saving to match the preprocessing
    applied at inference time (same as ``NDTiffGrid(path, background=bg)``).

    Parameters
    ----------
    archive_dir : str
        Root of the annotated archive (contains ``bf_pointer`` and
        ``processing/{rois,masks,labels}``).
    out_dir : str
        Output directory.  Sub-directories ``train_x``, ``train_y``,
        ``test_x``, ``test_y`` are created automatically.
    n_frames : int
        Number of frames to sample randomly (default 400).
    seed : int
        Random seed for reproducibility (default 42).
    n_bg_frames : int
        Number of frames averaged to compute the background (default 100).
        Pass 0 to disable background subtraction.
    """
    archive_dir = Path(archive_dir)
    out_dir = Path(out_dir)

    # Create output directories
    for sub in ('train_x', 'train_y', 'test_x', 'test_y'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    (out_dir / 'model').mkdir(parents=True, exist_ok=True)

    # Discover available frame indices
    all_indices = _discover_frame_indices(archive_dir)
    print(f'Found {len(all_indices)} annotated frames in archive.')

    rng = np.random.default_rng(seed)
    sampled = rng.choice(all_indices, size=min(n_frames, len(all_indices)),
                         replace=False)
    sampled = sorted(sampled.tolist())

    # 80/20 train/test split
    n_train = int(0.8 * len(sampled))
    train_indices = sampled[:n_train]
    test_indices = sampled[n_train:]
    print(f'Sampled {len(sampled)} frames → {len(train_indices)} train, '
          f'{len(test_indices)} test.')

    # Save index log
    np.save(str(out_dir / 'frame_index.npy'), np.array(sampled))

    # Load NDTiff grid — compute and apply background to match inference preprocessing
    raw_grid = NDTiffGrid(archive_dir / 'bf_pointer')
    print(f'NDTiffGrid loaded: {raw_grid.sequence_size()} frames, '
          f'shape {raw_grid.array_shape()}')

    if n_bg_frames > 0:
        bg = _compute_background(raw_grid, n_bg_frames)
        grid = NDTiffGrid(archive_dir / 'bf_pointer', background=bg)
        print(f'  Background subtraction enabled (n_bg_frames={n_bg_frames}).')
    else:
        grid = raw_grid
        print('  Background subtraction disabled.')

    def _write_split(
            indices: list[int],
            x_dir: Path,
            y_dir: Path,
            split_name: str,
    ) -> None:
        skipped = 0
        written = 0
        for frame_idx in tqdm(indices, desc=f'Processing {split_name}'):
            result = _process_frame(grid, archive_dir, frame_idx)
            if result is None:
                skipped += 1
                continue
            img, rois, instance_map, labels = result
            tag = f'{frame_idx:04d}'
            np.save(str(x_dir / f'img_{tag}.npy'), img)
            np.savez(str(y_dir / f'ann_{tag}.npz'),
                     roi=rois,
                     mask=instance_map,
                     label=labels)
            written += 1
        print(f'  {split_name}: wrote {written}, skipped {skipped} (no larvae).')

    _write_split(train_indices, out_dir / 'train_x', out_dir / 'train_y', 'train')
    _write_split(test_indices,  out_dir / 'test_x',  out_dir / 'test_y',  'test')

    print(f'\nDone. Training data written to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--archive_dir',
        required=True,
        help='Root of the annotated L1 archive dataset',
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
        help='Number of frames to sample (default: 400)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)',
    )
    parser.add_argument(
        '--n_bg_frames',
        type=int,
        default=100,
        help='Frames averaged for background subtraction; 0 disables it (default: 100)',
    )
    args = parser.parse_args()
    prepare(
        archive_dir=args.archive_dir,
        out_dir=args.out_dir,
        n_frames=args.n_frames,
        seed=args.seed,
        n_bg_frames=args.n_bg_frames,
    )
