# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**l1-tracking** is a multi-stage analysis pipeline for C. elegans L1 motility immediately after hatching, using bright-field (BF) microscopy image data. It detects embryos and L1s, extracts ROIs and segmentations, tracks individual L1 motion, and measures basic locomotion behaviors.

## Development Rules

- All installs should be done within the venv. 
- Stop after each task and wait for approval before continuing.
- Run tests after any code changes.
- All functions must have type hints on inputs and outputs and a docstring.

## Commands

```bash
# Run tests
python tracking/skeletonizer/test.py
```

There is no package install step yet; modules are imported directly from the repo root.

## Code Architecture

The `tracking/` package is the sole module. `tracking/__init__.py` defines:

- `EMOTILITY_CFG` — environment variable pointing to a config file
- `DIR_SCHEMA` — maps logical names (`rois`, `masks`, `labels`, `skeletons`, `links`, `tracks`, `init_index`) to path templates relative to a data root; indexed paths use `{:04d}` format strings for frame indices
- `safe_join(base, *parts)` — constructs a `Path` from optional base + parts
- `@path_file` / `@path_indexed_file` — decorators that wrap a function returning a `DIR_SCHEMA` key; the decorated function takes `(dir_data)` or `(idx, dir_data)` and returns the resolved `Path`, creating parent directories automatically

Planned submodules (not yet implemented):
- `tracking/skeletonizer/` — skeletonizes larval binary masks; entry is a function accepting mask and labels arrays
- `tracking/tracker.py` — detection parsing, Kalman filtering, Hungarian assignment, and occlusion detection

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

Planned outputs written by tracker:
- `processing/trajectories.csv` — centroid + speed per track per frame
- `processing/skeletons.csv` — ordered skeleton points per track per frame
- `processing/metrics.csv` — per-track summary on clean frames only
- `processing/occlusions.csv` — collision events with timestamp and track IDs

## L1 Detection and Segmentation

Currently relying on legacy L1 segmentations. Images are captured every 5 seconds for 300 minutes; 8–12 embryos per field with roughly synchronized staging. Each ROI is 80×80 pixels.

## Skeletonization

Each larval instance mask is skeletonized. Endpoint pixels (neighbours == 1) are the two body tips; the skeleton is ordered tip-to-tip via least-cost path. Output: ordered coordinate array, arc length in pixels, tip positions.

## Tracking Pipeline (planned)

1. **Detection parsing** — each non-zero label → dict with `{label, cx, cy, area, skeleton, arc_length, tips}`
2. **Kalman filter** — 4-state constant-velocity model `[x, y, vx, vy]`; all tracks predict before association each frame
3. **Hungarian assignment** — cost matrix of Euclidean distances; `scipy.optimize.linear_sum_assignment`; assignments > `--max-dist` are gated out; unmatched detections spawn new tracks; unmatched tracks pruned after `--max-missed` frames
4. **Occlusion detection** — if matched detection area > `--area-ratio × track rolling mean area`, a collision is inferred; Kalman continues predicting through occlusion to maintain identity

Key CLI parameters: `--px-um`, `--max-dist`, `--max-missed`, `--area-ratio`.
