# Detection Training — Setup & Workflow

## Problem solved

`objectdetector_maskrcnn.py train training/embryo_maskrcnn.ini` crashed with
`num_samples=0` because the training directories did not exist. The annotation
pipeline had already produced per-frame JSON/RLE files in the correct format;
a data preparation step was missing.

---

## Architecture

Two separate Mask R-CNN detectors (see `improve_detection.md` for rationale):

| Detector | Config | Label 1 | Label 2 | `num_classes` |
|----------|--------|---------|---------|---------------|
| Embryo   | `training/embryo_maskrcnn.ini` | unhatched | hatching | 3 |
| Larva    | `training/larva_maskrcnn.ini`  | free larva | — | 2 |

Training is on **raw BF frames** (no background subtraction).

---

## Data sources

Annotations live under each acquisition's processing directory:

```
<data_dir>/processing/
  embryo/masks/masks_{:04d}.json   -- {boxes, labels, masks (RLE)} for each frame
  larval/masks/masks_{:04d}.json   -- same format; labels are 2 (remapped to 1)
```

Current annotated acquisition:
```
~/bigd1/embryomotility/data/scope_0_l1/n2/20260410/l1
```
- Embryo: ~3407 annotated frames
- Larval: ~300 annotated frames

---

## Prepare training data

Script: `scripts/prepare_training_json.py`

```bash
source ~/.venv/embryomotility/bin/activate

# Embryo detector
python scripts/prepare_training_json.py \
    --data_dir ~/bigd1/embryomotility/data/scope_0_l1/n2/20260410/l1 \
    --detector embryo \
    --out_dir /mnt/data/embryomotility/training/embryo_maskrcnn \
    --n_frames 3407          # omit to default to 400

# Larva detector (remaps label 2 → 1)
python scripts/prepare_training_json.py \
    --data_dir ~/bigd1/embryomotility/data/scope_0_l1/n2/20260410/l1 \
    --detector larva \
    --out_dir /mnt/data/embryomotility/training/larva_maskrcnn
```

Output layout (same for both detectors):
```
{out_dir}/
  train_x/img_{idx:04d}.npy   -- uint8 (H,W) raw BF frame
  train_y/ann_{idx:04d}.json  -- {boxes, labels, masks} RLE
  test_x/  test_y/            -- 20% held-out split
  model/                      -- checkpoint writes go here
  frame_index.npy             -- sampled indices for reproducibility
```

Frames with no annotated instances are skipped automatically.

---

## Train

```bash
source ~/.venv/embryomotility/bin/activate

python scripts/objectdetector_maskrcnn.py train training/embryo_maskrcnn.ini \
    -e 20 --batch_size 4 --augment --mixed_precision --checkpoint_interval 5

python scripts/objectdetector_maskrcnn.py train training/larva_maskrcnn.ini \
    -e 20 --batch_size 4 --augment --mixed_precision --checkpoint_interval 5
```

Model weights saved to:
- `/mnt/data/embryomotility/training/embryo_maskrcnn/model/model_weights.pth`
- `/mnt/data/embryomotility/training/larva_maskrcnn/model/model_weights.pth`

---

## Inference — `scripts/l1_detection.py`

Runs trained detectors on a full acquisition.  Requires `--detector embryo|larva`
(now mandatory).  Inference uses **raw BF frames** — no background subtraction —
to match training conditions.  Outputs go to detector-specific subdirectories:

```
<data_dir>/processing/embryo/{rois,masks,labels}/
<data_dir>/processing/larval/{rois,masks,labels}/
```

### Modes

| Mode | Description |
|------|-------------|
| `detect` | Run over all frames (threaded loader + saver) |
| `validate` | Plot predicted boxes on 4 random frames for visual QC |
| `parallel_detect` | Process a chunk of frames (`--job_id` / `--num_jobs`) |

### Usage

```bash
source ~/.venv/embryomotility/bin/activate

# Embryo detector — num_classes=3 (background + unhatched + hatching)
python scripts/l1_detection.py -m detect \
    -d <data_dir> \
    --detector embryo \
    --model_path /mnt/data/embryomotility/training/embryo_maskrcnn/model/model_weights.pth

# Larva detector — num_classes=2 (background + free larva)
python scripts/l1_detection.py -m detect \
    -d <data_dir> \
    --detector larva \
    --model_path /mnt/data/embryomotility/training/larva_maskrcnn/model/model_weights.pth

# Visual QC (requires detect to have been run first)
python scripts/l1_detection.py -m validate -d <data_dir> --detector embryo
python scripts/l1_detection.py -m validate -d <data_dir> --detector larva

# Parallel (e.g. 4 jobs)
python scripts/l1_detection.py -m parallel_detect \
    -d <data_dir> --detector larva \
    --model_path <path> --job_id 0 --num_jobs 4
```

Optional flags: `--roi_x` (default 80), `--roi_y` (default 80), `--threshold` (default 0.5).

---

## Tracking — `scripts/run_l1_tracking.py`

Only larval detections feed into tracking (embryos are stationary). The script
reads from `processing/larval/masks/` (via `path_larval_masks`) and uses
`larva_label=1` matching the larva detector's output.

```bash
source ~/.venv/embryomotility/bin/activate

python scripts/run_l1_tracking.py -m run -d <data_dir>

# Optional overrides
python scripts/run_l1_tracking.py -m run -d <data_dir> \
    --max_dist 50 --max_missed 5 --area_ratio 1.5 --dt 5.0

# Regenerate validation plot only
python scripts/run_l1_tracking.py -m validate -d <data_dir>
```

Outputs written to `<data_dir>/processing/`:
- `trajectories.csv` — centroid, speed, occluded flag per track per frame
- `skeletons.csv` — skeleton point coordinates per track per frame
- `metrics.csv` — per-track summary (non-occluded frames only)
- `occlusions.csv` — collision events with frame index and involved track IDs

---

## Key files

| File | Purpose |
|------|---------|
| `scripts/l1_detection.py` | Inference: run detectors on a full acquisition |
| `scripts/run_l1_tracking.py` | Track larvae from `processing/larval/masks/`; write CSVs |
| `scripts/prepare_training_json.py` | Assemble train/test splits from per-frame JSONs |
| `scripts/objectdetector_maskrcnn.py` | Train / evaluate Mask R-CNN |
| `training/embryo_maskrcnn.ini` | Embryo detector config & paths |
| `training/larva_maskrcnn.ini` | Larva detector config & paths |
| `pipemanager/pipemanager/imgstruct.py` | `NDTiffGrid` — BF frame loader |
| `tracking/detection.py` | `encode_masks_list` / `decode_masks_list` — RLE codec |
