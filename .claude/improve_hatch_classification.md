# Improving Hatch Classification

## Original Problem

`scripts/run_hatch_classifier.py` used a ResNet-18 trained on raw 40×40 brightfield image crops to classify each frame as hatched / not hatched. It performed poorly because it used the wrong input feature — subtle pixel appearance changes — when the actual hatching signal is geometric: does the worm's body extend outside the egg shell boundary?

Secondary issue: training used a random frame-level train/val split, so frames from the same embryo appeared in both sets. Near-identical consecutive frames inflated val accuracy to ~99.7% while the model failed to generalise to new embryos.

## Geometric Replacement

`scripts/run_hatch_detector.py` replaces the classifier with a direct geometric check:

1. Load fixed embryo ROI positions from `rois_fixed.npy` (N×4 boxes in full-image px)
2. Build a 24×24 px tight box centred on each embryo ROI (`--tight-half 12`)
3. Single pass over all frames: for each frame load `larval/rois/rois_{t:04d}.npy` and check if any larval centroid falls inside each tight box
4. Declare a hatch event at the start of the first run of ≥8 consecutive frames with a centroid hit (`--min-run 8`)
5. Write results to `processing/embryo/hatch_frames.json` (same format as classifier)

Runs in ~3 seconds for a 3600-frame acquisition (single pass, 3600 file reads total).

## Accuracy on 20260413 Test Set (9 embryos with manual ground truth)

| embryo | detector | manual | diff | result |
|--------|----------|--------|------|--------|
| 0 | 305 | 305 | 0 | ✓ |
| 1 | 147 | 15 | +132 | ✗ |
| 2 | 3258 | 3235 | +23 | ✓ |
| 3 | 285 | 210 | +75 | ✗ |
| 4 | -1 | -1 | — | ✓ |
| 5 | 9 | 393 | -384 | ✗ |
| 6 | 1440 | 1432 | +8 | ✓ |
| 7 | 326 | 351 | -25 | ✓ |
| 8 | 780 | 3310 | -2530 | ✗ |
| 9 | -1 | 367 | — | ✗ |
| 10 | 1214 | 1213 | +1 | ✓ |

5/9 within 30 frames; 3 false positives from wandering larvae; 2 missed.

## Remaining Problem: Crowded Field

Embryos are only 50–90 px apart. After early-hatching worms emerge they wander into neighbouring embryo ROIs, causing false positives for late-hatching embryos (e.g., embryo 8 triggers at frame 780, true hatch is 3310).

## Next Steps

1. **Associate larval tracks with source embryos** — cross-reference `trajectories_linked.csv` track origins against embryo ROIs to exclude foreign worms from the centroid check. Requires tracking to be complete before running detector.
2. **Tune parameters** — `--tight-half` and `--min-run` may need adjustment per dataset (embryo spacing varies).
3. **Handle missed detections** — embryos not detected by the larval detector at hatch time (embryo 9) may need a fallback signal, e.g., disappearance of the embryo mask.

## Key Files

| File | Purpose |
|------|---------|
| `scripts/run_hatch_detector.py` | Geometric detector (current approach) |
| `scripts/run_hatch_classifier.py` | Original neural network classifier (keep as fallback) |
| `scripts/train_hatch_classifier.py` | Classifier training (broken val split at lines 451–460) |
| `processing/embryo/rois_fixed.npy` | Fixed embryo ROI boxes (N×4) |
| `processing/larval/rois/rois_{t:04d}.npy` | Per-frame larval detection boxes |
| `processing/embryo/hatch_frames.json` | Output: per-embryo hatch frame index |
