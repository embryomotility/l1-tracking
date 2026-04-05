# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**l1-tracking** is a multi-stage analysis pipeline for C. elegans L1 motility immediately after hatching, using bright-field (BF) microscopy image data. It detects embryos and L1s, extracts ROIs and segmentations, tracks individual L1 motion, and measures basic locomotion behaviors.

## Development Rules

- All installs should be done within the venv. 
- Stop after each task and wait for approval before continuing.
- Run tests after any code changes.
- All functions must have type hints on inputs and outputs and a docstring.
- All unit tests go in `/unittest`. Test files are named `test_<module>.py`.

## Commands

```bash
# Activate venv
source ~/.venv/embryomotility/bin/activate

# Run unit tests
pytest unittest/

# Run visual tests
python tracking/skeletonizer/test.py
```

There is no package install step yet; modules are imported directly from the repo root.

## Code Architecture

The `tracking/` package is the sole module. `tracking/__init__.py` defines:

- `EMOTILITY_CFG` — environment variable pointing to a config file
- `DIR_SCHEMA` — maps logical names (`rois`, `masks`, `labels`, `skeletons`, `links`, `tracks`, `init_index`) to path templates relative to a data root; indexed paths use `{:04d}` format strings for frame indices
- `safe_join(base, *parts)` — constructs a `Path` from optional base + parts
- `@path_file` / `@path_indexed_file` — decorators that wrap a function returning a `DIR_SCHEMA` key; the decorated function takes `(dir_data)` or `(idx, dir_data)` and returns the resolved `Path`, creating parent directories automatically

Implemented submodules:
- `tracking/skeletonizer/` — skeletonizes larval binary masks; entry points are `skeletonize_instance(binary_mask)` and `skeletonize_mask(mask, labels)`
- `tracking/tracker.py` — detection parsing (`DetectionParser`), Kalman filtering (`KalmanTrack`), multi-target tracking with Hungarian assignment and occlusion detection (`Track`, `Tracker`)

## Data Schema

```
data_root/
├── acquisition/          # symlink to raw microscopy acquisition
├── bf_pointer/           # symlink to the specific brightfield image directory
├── processing/
│   ├── rois/             # rois_{:04d}.npy — 80×80 crops per frame
│   ├── masks/            # masks_{:04d}.npy — shape [num_rois, H, W]
│   ├── labels/           # labels_{:04d}.npy — 1=embryo, 2=larvae
│   ├── skeletons/        # skeletons_{:04d}.npy — ordered coords per larva
│   ├── link_detections.pkl
│   ├── tracks_index.npy
│   └── init_index.npy
├── results/
│   ├── dispersal.npy
│   ├── distances.npy
│   ├── roam_distance.npy
│   └── speed.npy
├── summary.csv
└── validation/masks/
```

Outputs written by tracker (accumulated from `Tracker.update()` return values):
- `processing/trajectories.csv` — centroid + speed + occluded flag per track per frame
- `processing/skeletons.csv` — ordered skeleton points per track per frame
- `processing/metrics.csv` — per-track summary on clean (non-occluded) frames only
- `processing/occlusions.csv` — collision events with frame index, timestamp, involved track IDs, and merged-blob centroid

## L1 Detection and Segmentation

Currently relying on legacy L1 segmentations. Images are captured every 5 seconds for 300 minutes; 8–12 embryos per field with roughly synchronized staging. Each ROI is 80×80 pixels.

## Pipeline Summary

### Stage 1 — Skeletonization (`tracking/skeletonizer`)

Each larval instance mask is skeletonized using Zhang-Suen morphological thinning (vectorised numpy; no scikit-image dependency). Each instance is cropped to its bounding box before thinning. Endpoint pixels (exactly one 8-connected skeleton neighbour) are identified as the two body tips; the skeleton is ordered tip-to-tip via a greedy 8-connected neighbour walk.

Entry points:
- `skeletonize_instance(binary_mask)` → `(coords, arc_length, (tip0, tip1))`
- `skeletonize_mask(mask, labels)` → dict keyed by label value
- `skeletonize_rois(rois)` → operates on pre-cropped 80×80 ROI stacks

### Stage 2 — Detection Parsing (`tracking/tracker.DetectionParser`)

Converts a frame's `(mask, labels)` pair into a list of detection dicts. Each non-zero label matching `larva_label` becomes one dict: `{label, cx, cy, area, skeleton, arc_length, tips}`. Skeletonization is called internally via `skeletonize_mask`.

### Stage 3 — Multi-Target Tracking (`tracking/tracker.Tracker`)

`Tracker.update(frame_idx, detections)` runs these steps each frame:

1. **Predict** — all active `KalmanTrack` instances (4-state constant-velocity model `[x, y, vx, vy]`) predict one step forward.
2. **Cost matrix** — Euclidean distances between predicted positions and detection centroids.
3. **Hungarian assignment** — `scipy.optimize.linear_sum_assignment`; assignments beyond `max_dist` are gated out.
4. **Update** — matched tracks absorb the detection (Kalman correction + area history).
5. **Occlusion detection** — if a matched detection's area exceeds `area_ratio × track rolling mean area`, nearby unmatched tracks are flagged `occluded=True` and a collision record is emitted.
6. **Miss counting** — unmatched tracks increment a miss counter; tracks exceeding `max_missed` are pruned.
7. **Spawning** — unmatched detections create new tracks.

Returns `(trajectory_rows, occlusion_rows)` per frame. Occluded tracks are not pruned; Kalman prediction continues so identity is maintained at re-emergence.

Key parameters: `--px-um`, `--max-dist`, `--max-missed`, `--area-ratio`.
