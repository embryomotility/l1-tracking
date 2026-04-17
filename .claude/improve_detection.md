# Improve detection

**Summary:** MaskRCNN is used to identify C. elegans embryos and newly hatched larval L1s. A sequence of 3600 large images is collected at 5-second intervals. Each large image is stitched together from 4 smaller images. 8–12 embryos are at the center of the large image; at the start of imaging at least one embryo has started to hatch.

**Detection Problem:** The detector needs to identify embryos and free larval worms. Embryos are dark oval objects that do not move. Larval worms hatch from embryos and crawl away. The current detector is confused by partially-hatched worms (head emerging but not yet free).

Script for training the detector: `../embryo-detection/scripts/objectdetector_maskrcnn.py`

## Architecture decision: two separate detectors

- **Embryo detector** — handles the full embryo lifecycle: unhatched (label 1) → hatching (label 2). Hatch timing (accurate to ±5 min) is derived from the transition frame recorded in `processing/embryo/hatch_frames.json`. No empty-shell class (not discernible at this magnification).
- **Larva detector** — detects free post-hatch worms only (label 1). Separate from embryo detection entirely.

False positives are deferred: the controlled environment keeps FP rate low; revisit after retraining on false negatives.

## ROI representation

**Decision:** move to true bounding boxes for all training data. The legacy 80×80 fixed ROI was a workaround to avoid generating bounding boxes during the first training round, not an intentional design choice. Poor centering in legacy data is a direct consequence of the bbox→center→fixed ROI translation step.

- MaskRCNN is designed around variable bounding boxes; training on fixed ROIs teaches the wrong inductive bias
- Tight boxes give the mask head a better crop (consistent foreground-to-background ratio)
- New annotation tooling (`add_detections.py`) already draws arbitrary bounding boxes
- Well-centered legacy 80×80 ROIs are valid as-is; poorly-centered ones should be imported, deleted, and redrawn with tight boxes using `add_detections.py`
- The data loader in `objectdetector_maskrcnn.py` must handle variable-size masks (decode per-instance rather than stacking a uniform array); masks are already stored this way via `encode_masks_list`/`decode_masks_list`

## Background subtraction

The current pipeline uses a fixed mean background (computed from the last third of frames) passed to `NDTiffGrid`. This fails because condensation builds up on the plate lid over the course of imaging, randomly diffusing light and creating spatially variable dark regions in background-subtracted images where the detector stops working. The worm is still visible in the raw image in these regions.

**Decision:** retrain on raw images first (no background subtraction). If the retrained detector still struggles in condensation-affected regions, switch to per-frame morphological background estimation (large morphological closing, kernel ~120px, applied outside the detector as a preprocessing step). All preprocessing must stay outside the detector — training images and inference preprocessing must match.

## Key objectives
1. Reliably (>99%) identify embryos.
2. Reliably (>99%) detect free larval worms.
3. Minimize false positives.
4. Differentiate two adjacent worms (useful but hard).

## Label schemas

| Detector | Label 1 | Label 2 |
|----------|---------|---------|
| Embryo   | unhatched | hatching (head emerging) |
| Larva    | free larva | — |

## Data layout

```
processing/
  flagged_frames.json          # frames with missing larval detections
  embryo/
    hatch_frames.json          # [{roi_id, cx, cy, created_at_frame, hatching_at_frame}, ...]
    rois/rois_{:04d}.npy
    masks/masks_{:04d}.json
    labels/labels_{:04d}.npy   # 1=unhatched, 2=hatching
  larval/
    rois/rois_{:04d}.npy
    masks/masks_{:04d}.json
    labels/labels_{:04d}.npy   # 1=larva
```


## Completed

  Step 0 — tracking/__init__.py
  Added 8 schema entries and path helpers:
  - path_flagged_frames(data_dir)
  - path_embryo_hatch_frames(data_dir)
  - path_embryo_rois/masks/labels(idx, data_dir)
  - path_larval_rois/masks/labels(idx, data_dir)

  Step 1 — viewer/flag_detections.py
  Navigate frames and press f to flag/unflag frames with missing *larval* detections
  (embryo detections are filtered out). Red border + [FLAGGED] tag on flagged frames.
  Press s to save processing/flagged_frames.json; autosaves on quit.

  Step 2 — viewer/annotate_embryos.py
  Click to place 80×80 embryo ROIs (cyan boxes, A0, A1…). ROIs carry forward through
  all frames. Press d to toggle delete mode (click near a box to remove it from that
  frame onward). Press h to toggle hatch mode (click near a box to mark its
  hatching_at_frame; box turns orange from that frame onward). Press s to write per-frame
  npy+JSON files to processing/embryo/ and the hatch-frame summary to
  processing/embryo/hatch_frames.json.

  Step 3 — viewer/add_detections.py
  Loads only flagged frames (supports --sample N --seed S to subsample). Click-drag to
  draw larval boxes, or click to place an 80×80 centred box. An Otsu threshold mask is
  computed automatically on commit (dark worm → foreground). Press e to enter brush mode:
  click a box to select it, left-drag to paint mask ON (green cursor), right-drag to erase
  (red cursor), [/] to resize brush. Press t to toggle mask overlay. Press u to undo last
  box. Autosaves when navigating between flagged frames and on quit. Masks stored per-
  instance (variable size) via encode_masks_list/decode_masks_list in tracking/detection.py.
  Writes to processing/larval/.
