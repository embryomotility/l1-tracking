
import os
from pathlib import Path
from typing import Optional

EMOTILITY_CFG = os.getenv('EMOTILITY_CFG')

PIPE_LOG = 'logs/pipeline.log'
LOG_FMT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'


DIR_SCHEMA = {

        # Fixed files
        'bf_pointer': 'bf_pointer',
        'rois': 'processing/rois/rois_{:04d}.npy',
        'masks': 'processing/masks/masks_{:04d}.json',
        'labels': 'processing/labels/labels_{:04d}.npy',
        'skeletons': 'processing/skeletons/skeletons_{:04d}.npy',
        'links': 'processing/link_detectections.pkl',
        'tracks': 'processing/tracks_index.npy',
        'init_index': 'processing/init_index.npy',
        'validation_skeletons': 'validation/skeletons/trial_{:02d}.png',

        # Annotation tool outputs (separate detector training data)
        'flagged_frames':  'processing/flagged_frames.json',
        'embryo_hatch_frames': 'processing/embryo/hatch_frames.json',
        'embryo_rois_fixed': 'processing/embryo/rois_fixed.npy',
        'embryo_rois_fixed_validation': 'validation/embryo_detection_frame0.png',
        'embryo_rois':     'processing/embryo/rois/rois_{:04d}.npy',
        'embryo_masks':    'processing/embryo/masks/masks_{:04d}.json',
        'embryo_labels':   'processing/embryo/labels/labels_{:04d}.npy',
        'larval_rois':     'processing/larval/rois/rois_{:04d}.npy',
        'larval_masks':    'processing/larval/masks/masks_{:04d}.json',
        'larval_labels':   'processing/larval/labels/labels_{:04d}.npy',

        }

def safe_join(base: Optional[str | Path], *parts: str | Path) -> Path:
    """
    Safely join a base path with additional path components.
    
    - base: str, Path, or None
    - parts: additional path components (str or Path)
    Returns a Path object.
    """
    # Normalize base to a Path, default to current directory if None
    base_path = Path(base) if base is not None else Path(".")
    
    # Join all parts, casting each to str first if needed
    for part in parts:
        base_path = base_path / str(part)
    
    return base_path

def path_file(func):
    def inner(dir_data: str | Path) -> Path:
        schema_key = func()
        fout = safe_join(dir_data,DIR_SCHEMA[schema_key])
        fout.parent.mkdir(parents=True, exist_ok=True)
        return fout
    return inner

def path_indexed_file(func):
    def inner(idx: int, dir_data: str | Path) -> Path:
        schema_key = func()
        fout = safe_join(dir_data,DIR_SCHEMA[schema_key].format(idx))
        fout.parent.mkdir(parents=True, exist_ok=True)
        return fout
    return inner

@path_file
def path_bf_pointer(*args):
    return 'bf_pointer'

@path_indexed_file
def path_rois(*args):
    return 'rois'

@path_indexed_file
def path_validation_skeletons(*args):
    return 'validation_skeletons'


@path_indexed_file
def path_masks_frame(*args: object) -> str:
    """Return the path to the per-frame mask file at index *idx*."""
    return 'masks'


@path_indexed_file
def path_labels_frame(*args: object) -> str:
    """Return the path to the per-frame labels file at index *idx*."""
    return 'labels'


@path_file
def path_flagged_frames(*args: object) -> str:
    """Return the path to the flagged frames JSON file."""
    return 'flagged_frames'


@path_file
def path_embryo_hatch_frames(*args: object) -> str:
    """Return the path to the embryo hatch-frame summary JSON file."""
    return 'embryo_hatch_frames'


@path_file
def path_embryo_rois_fixed(*args: object) -> str:
    """Return the path to the fixed embryo ROI array (frame-0 detection only)."""
    return 'embryo_rois_fixed'


@path_file
def path_embryo_rois_fixed_validation(*args: object) -> str:
    """Return the path to the frame-0 embryo detection validation image."""
    return 'embryo_rois_fixed_validation'


@path_indexed_file
def path_embryo_rois(*args: object) -> str:
    """Return the path to the per-frame embryo ROI bounding boxes at index *idx*."""
    return 'embryo_rois'


@path_indexed_file
def path_embryo_masks(*args: object) -> str:
    """Return the path to the per-frame embryo mask file at index *idx*."""
    return 'embryo_masks'


@path_indexed_file
def path_embryo_labels(*args: object) -> str:
    """Return the path to the per-frame embryo labels file at index *idx*."""
    return 'embryo_labels'


@path_indexed_file
def path_larval_rois(*args: object) -> str:
    """Return the path to the per-frame larval ROI bounding boxes at index *idx*."""
    return 'larval_rois'


@path_indexed_file
def path_larval_masks(*args: object) -> str:
    """Return the path to the per-frame larval mask file at index *idx*."""
    return 'larval_masks'


@path_indexed_file
def path_larval_labels(*args: object) -> str:
    """Return the path to the per-frame larval labels file at index *idx*."""
    return 'larval_labels'



