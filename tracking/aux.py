
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

EMOTILITY_CFG = os.getenv('EMOTILITY_CFG')

PIPE_LOG = 'logs/pipeline.log'
LOG_FMT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

PIPE_SCHEMA = {
        'initiated': 1,
        'completed': 2
        }


def _shm_dir() -> Path:
    if sys.platform != 'win32' and hasattr(os, 'name') and os.name == 'posix':
        shm = Path('/dev/shm')
        if shm.exists():
            return shm
    return Path(tempfile.gettempdir())


def path_tmp_burst_data() -> Path:
    return _shm_dir() / 'burst_data.npy'


def path_tmp_image_data() -> Path:
    return _shm_dir() / 'image_data.npy'


def path_tmp_masks() -> Path:
    return _shm_dir() / 'masks.npy'


def path_tmp_l1_background() -> Path:
    """Return the shared-memory path for the L1 background array."""
    return _shm_dir() / 'l1_background.npy'


def path_bf_pointer(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'bf_pointer'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_rois(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'rois.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_rois_frame(idx: int, dataset_dir: Path) -> Path:
    """Return the path to the per-frame ROI file at index *idx*.

    Parameters
    ----------
    idx : int
        Frame index.
    dataset_dir : Path
        Root data directory.

    Returns
    -------
    Path
        ``<dataset_dir>/processing/rois/rois_{idx:04d}.npy``
    """
    fout = Path(dataset_dir) / 'processing' / 'rois' / f'rois_{idx:04d}.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_masks(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'masks.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_masks_frame(idx: int, dataset_dir: Path) -> Path:
    """Return the path to the per-frame mask JSON file at index *idx*.

    Parameters
    ----------
    idx : int
        Frame index.
    dataset_dir : Path
        Root data directory.

    Returns
    -------
    Path
        ``<dataset_dir>/processing/masks/masks_{idx:04d}.json``
    """
    fout = Path(dataset_dir) / 'processing' / 'masks' / f'masks_{idx:04d}.json'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_fold_stage(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'fold_stage.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_validation_detection(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'validation' / 'embryo_detection.png'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_validation_stage(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'validation' / 'embryo_stage.png'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_validation_hatch(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'validation' / 'embryo_hatch.png'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_hatch_index(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'hatch_index.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_model_fit(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'model_fit.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_pixel_proportion(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'proportion_pixel_change.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_summary(dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'summary.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_pixel_change(idx: int, dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'pixel_change' / f'pixel_change_{idx:03d}.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_pixel_norm(idx: int, dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'pixel_norm' / f'pixel_norm_{idx:03d}.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_pixel_background(idx: int, dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'processing' / 'pixel_background' / f'pixel_background_{idx:03d}.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_plot_motility_fit(idx: int, dataset_dir: Path) -> Path:
    fout = Path(dataset_dir) / 'results' / 'motility_fit' / f'mfit_{idx:03d}.svg'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_trajectories(dataset_dir: Path) -> Path:
    """Return the path to the per-frame trajectory CSV."""
    fout = Path(dataset_dir) / 'processing' / 'trajectories.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_trajectories_linked(dataset_dir: Path) -> Path:
    """Return the path to the link-corrected trajectory CSV (working copy)."""
    fout = Path(dataset_dir) / 'processing' / 'trajectories_linked.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_skeletons_linked(dataset_dir: Path) -> Path:
    """Return the path to the link-corrected skeleton-points CSV (working copy)."""
    fout = Path(dataset_dir) / 'processing' / 'skeletons_linked.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_metrics_linked(dataset_dir: Path) -> Path:
    """Return the path to the link-corrected per-track metrics CSV (working copy)."""
    fout = Path(dataset_dir) / 'processing' / 'metrics_linked.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_tracklet_links(dataset_dir: Path) -> Path:
    """Return the path to the manual tracklet-link corrections JSON."""
    fout = Path(dataset_dir) / 'processing' / 'tracklet_links.json'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_tracklet_swaps(dataset_dir: Path) -> Path:
    """Return the path to the manual track-swap corrections JSON."""
    fout = Path(dataset_dir) / 'processing' / 'tracklet_swaps.json'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_worm_index(dataset_dir: Path) -> Path:
    """Return the path to the aggregated worm-identity index CSV."""
    fout = Path(dataset_dir) / 'processing' / 'worm_index.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_worm_tracks(dataset_dir: Path) -> Path:
    """Return the path to the worm-keyed trajectory CSV."""
    fout = Path(dataset_dir) / 'processing' / 'worm_tracks.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_worm_tracks_npy(dataset_dir: Path) -> Path:
    """Return the path to the dense worm-track array (shape W×T×3, float32)."""
    fout = Path(dataset_dir) / 'processing' / 'worm_tracks.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_worm_tracks_ids(dataset_dir: Path) -> Path:
    """Return the path to the worm-id index for worm_tracks.npy (one worm_id per row)."""
    fout = Path(dataset_dir) / 'processing' / 'worm_tracks_ids.npy'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_worm_tracks_assigned_csv(dataset_dir: Path) -> Path:
    """Return the path to the human-readable companion CSV for worm_tracks.npy."""
    fout = Path(dataset_dir) / 'processing' / 'worm_tracks_assigned.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_deleted_worms(dataset_dir: Path) -> Path:
    """Return the path to the deleted-worm-ids JSON (worm_ids excluded from tracking)."""
    fout = Path(dataset_dir) / 'processing' / 'deleted_worms.json'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_skeletons_csv(dataset_dir: Path) -> Path:
    """Return the path to the per-frame skeleton-points CSV."""
    fout = Path(dataset_dir) / 'processing' / 'skeletons.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_metrics(dataset_dir: Path) -> Path:
    """Return the path to the per-track summary metrics CSV."""
    fout = Path(dataset_dir) / 'processing' / 'metrics.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_occlusions(dataset_dir: Path) -> Path:
    """Return the path to the collision-event CSV."""
    fout = Path(dataset_dir) / 'processing' / 'occlusions.csv'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_validation_tracking(dataset_dir: Path) -> Path:
    """Return the path to the tracking validation image."""
    fout = Path(dataset_dir) / 'validation' / 'tracking.png'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def path_validation_worm_tracks(dataset_dir: Path) -> Path:
    """Return the path to the per-worm trajectory validation figure."""
    fout = Path(dataset_dir) / 'validation' / 'worm_tracks.svg'
    fout.parent.mkdir(parents=True, exist_ok=True)
    return fout


def setup_logging(dataset_dir: Path, name: Optional[str] = None) -> logging.Logger:
    level_str = os.getenv('LOG_LEVEL', 'INFO')
    level = getattr(logging, level_str.upper(), logging.INFO)

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)

    log_dir = Path(dataset_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / (f'{name}.log' if name else 'pipeline.log')

    formatter = logging.Formatter(LOG_FMT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    return logger
