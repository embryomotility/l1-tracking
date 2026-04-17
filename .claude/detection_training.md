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

## Key files

| File | Purpose |
|------|---------|
| `scripts/prepare_training_json.py` | Assemble train/test splits from per-frame JSONs |
| `scripts/objectdetector_maskrcnn.py` | Train / evaluate Mask R-CNN |
| `training/embryo_maskrcnn.ini` | Embryo detector config & paths |
| `training/larva_maskrcnn.ini` | Larva detector config & paths |
| `pipemanager/pipemanager/imgstruct.py` | `NDTiffGrid` — BF frame loader |
| `tracking/detection.py` | `encode_masks_list` / `decode_masks_list` — RLE codec |
