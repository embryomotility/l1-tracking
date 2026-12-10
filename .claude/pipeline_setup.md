# L1 tracking pipeline setup

## Summary
This represents the plan to merge L1 tracking into the analysis pipeline.  A sequence of 3600 large images is collected at 5-second intervals. Each large image is stitched together from 4 smaller images. 8–12 embryos are at the center of the large image; at the start of imaging at least one embryo has started to hatch.

environmental variable EMOTILITY_ROOT is the root directory of data and training data



## Strategy
Implementing a continuous training strategy. For each dataset: 
    1. Apply current deep learning models.
    2. Manually correct errors.
    3. Store the manually corrected errors into a training data repository.
    4. Retrain models with training data repository. 

**Data versioning:**
Training models will be versioned with 'v\*'. We will keep the 3 most recent models. A directory called 'current_model' will sym link to the most recent model.
    
### Two phases
Split into two phases:
    1. Detection
    2. Tracking

### Detection
Two detectors and one hatch classifier
- Detector 1: Detect unhatched embryos in the first frame.
    - Embryo ROIs from first frame are projected to subsequent frames until a hatch is detected
- Hatch classifier: In each frame, assesses each embryo ROI classifies as `hatched` or `unhatched`. 
    - When 5 sequential frames are classifed as `hatch`. The embryo ROI is no longer projected to subsequent frames
- Detector 2: Detects larva worms. 

Detections will be manually reviewed to ensure 100% detection accuracy prior to moving to tracking. 

### Tracking
Tracking assumes Detection is 100% accurate. Two trackers will be implemented in parallel.
- Tracker 1: Uses bounding box overlap between frames to link detections across frames.
- Tracker 2: Uses a pairwise MLP to score candidate matches between consecutive frames.

Initially, we will rely mostly on Tracker 1. As Tracker 2 improves with training we will switch over.

#### MLP Tracker: Matching Formalization

Tracking across consecutive frames t → t+1 is formulated as finding an assignment M ⊆ V_t × V_{t+1}, where V_t is the set of n_t ROIs in frame t.

For each candidate pair (i, j) with ROI i in frame t and ROI j in frame t+1, a pairwise feature vector **z**_{ij} is constructed. Features are listed in order of expected discriminative utility:

**Primary — skeleton shape similarity** (key disambiguating signal when worms are spatially close):
- skel_cos: cosine similarity between ordered skeleton coordinate arrays **s**_i and **s**_j (flattened tip-to-tip sequences, padded to fixed length)
- skel_iou: IoU between the two skeleton point sets (using a small dilation kernel to account for subpixel differences)
- Δtip: minimum tip-to-tip distance min(||tip0_i − tip0_j||, ||tip0_i − tip1_j||) normalized by image dims (handles head/tail flip)
- Δcurv: absolute difference in mean body curvature (arc length normalized)

**Secondary — motion consistency:**
- Δ(c_x, c_y): centroid displacement (normalized by image dims), expected to align with recent velocity
- Δarc: log ratio of arc lengths log(arc_j / arc_i)

**Tertiary — spatial and appearance context:**
- Δarea: log area ratio log(area_j / area_i)
- cos_sim: cosine similarity between backbone visual features **f**_i and **f**_j (ResNet features from 80×80 ROI crops)
- b_i, b_j ∈ {0,1}: boundary flags for each ROI

The MLP maps **z**_{ij} → s_{ij} ∈ ℝ, a scalar match score. Scores for all pairs form the affinity matrix **S** ∈ ℝ^{n_t × n_{t+1}}.

**Soft assignment.** Sinkhorn normalization is applied to **S** to produce a doubly-stochastic matrix **P** ∈ ℝ^{n_t × n_{t+1}}, where P_{ij} approximates the probability that ROI i in frame t corresponds to ROI j in frame t+1.

**Hard assignment.** At inference, the Hungarian algorithm is applied to −**S** to produce the final one-to-one matching. Unmatched nodes (FOV entries/exits) are handled per the three tracking scenarios below.

#### MLP Tracker: Loss Function

Training uses ground-truth assignment matrices **Y** ∈ {0,1}^{n_t × n_{t+1}} derived from manually corrected tracks (stored in `EMOTILITY_ROOT/training/l1/mlp_tracker`). Y_{ij} = 1 if ROI i in frame t and ROI j in frame t+1 belong to the same track.

Because true matches are sparse (at most min(n_t, n_{t+1}) positives vs. n_t·n_{t+1} total pairs), focal loss is used to down-weight easy negatives:

L_focal = − (1 / n_t n_{t+1}) Σ_{ij} [ Y_{ij} (1−P_{ij})^γ log P_{ij} + (1−Y_{ij}) P_{ij}^γ log(1−P_{ij}) ]

with γ = 2 as default.

#### MLP Tracker: Training Procedure

Training data is built from manually corrected track sequences:
1. For each consecutive frame pair (t, t+1) in a corrected sequence, construct (**z**_{ij}, Y_{ij}) pairs for all i, j.
2. Visual features **f**_i are extracted from 80×80 ROI crops using a ResNet backbone pretrained on the embryo/larva detection task (transfer learning).
3. The MLP is trained with L_focal using Adam (lr=1e-3), batch size = all pairs from one frame pair.
4. Training follows the continuous strategy: retrain after each new corrected dataset is added to `EMOTILITY_ROOT/training/l1/mlp_tracker`. Models are versioned per the data versioning scheme (v* prefix, keep 3 most recent).

**Three tracking scenarios:**
1. Frame i and i+1 have the same number of ROIs
    - Match all ROIs in i+1 to ROIs in i
2. Frame i has more ROIs than frame i+1
    - A larval worm has left the field of view
    - Identify which ROI was on the boundary in i. Boundary ROIs defined as ROI whose center is within 50 pixels of the edge of the image. Match the remaining non-boundary ROIs in i to all ROIs in i+1.
3. Frame i has fewer ROIs than frame i+1. 
    - A worm that previously left FOV has returned to the FOV.
    - Add the now ROI as a new tracking index but note that this index cannot be linked to original embryos.
    - Match all ROIs in frame i to frame i + 1. 

Initially, we will rely mostly on Tracker 1. But as Tracker 2 improves with training we will switch over. 

## Workflow for each dataset
1. Detect embryos in the first frame using a trained detector.
    - `scripts/l1_detection.py` (mode: `detect_once`) — runs Mask R-CNN embryo detector on frame 0; saves fixed ROI boxes to `processing/embryo/rois_fixed.npy`
    - **Example (embryo):** `--detector` is required for every mode. Use `--roi_x 40 --roi_y 40` for the embryo detector:
      ```
      python scripts/l1_detection.py -m detect_once --detector embryo -d <dataset_root> \
          --model_path $EMOTILITY_ROOT/training/l1/embryo_maskrcnn/model/model_weights.pth \
          --roi_x 40 --roi_y 40 --threshold 0.5 --crop_h 300 --crop_w 400
      ```
    - `scripts/l1_detection.py` (mode: `validate_once`) — overlays saved ROI boxes on frame 0 and writes `validation/embryo_detection_frame0.png` for visual QC
    - **Center-crop preprocessing:** pass `--crop_h 300 --crop_w 400` to both modes; detector runs on the 300×400 center region only (where all embryos reside), then translates boxes back to full-image coordinates before saving. Requires the embryo model to have been trained with the same crop (see `training/embryo_maskrcnn.ini` `[preprocessing]` section). The larval detector (`detect` mode) runs on the full image — no crop args needed.
    - **Training:** `python scripts/objectdetector_maskrcnn.py train training/embryo_maskrcnn.ini` applies the crop automatically via the ini; `training/larva_maskrcnn.ini` has no `[preprocessing]` section so larval training uses the full image unchanged.
    - **Duplicate suppression:** `predict_detection_bb` in `tracking/detection.py` applies greedy IoU NMS on fixed-size boxes after inference (`nms_iou_threshold=0.3` default) to prevent the same embryo receiving two overlapping detections. This is a post-processing step independent of training quality.
2. Manually correct any detection errors in the first frame. 
    - `viewer/annotate_embryos.py` — interactive click-to-place ROI tool; saves corrected rois/masks/labels to `processing/embryo/`
    - Saving also rewrites `processing/embryo/rois_fixed.npy` with the corrected boxes (the original `detect_once` output is kept once as `rois_detected.npy`), so `validate_once`, the hatch classifier and aggregation all use the corrections. `roi_id` in `hatch_frames.json` is the row index in `rois_fixed.npy`.
    - New boxes are always back-filled to frame 0; delete the old box at frame 0 (`d`) first if you are re-drawing an embryo.
    - After corrections, append the corrected frame(s) to the central training repository:
      ```
      python scripts/append_training_data.py \
          --data_dir <dataset_root> --detector embryo \
          --out_dir $EMOTILITY_ROOT/training/embryo_maskrcnn \
          --frames <frame_idx ...>   # or --all_frames
      ```
    - The script is idempotent; re-running will not duplicate samples. Provenance is tracked in `manifest.csv` at the repository root (`idx, source_dataset, source_frame, split, corrected, date_added`).
    - The repository accumulates corrections across all datasets; each retrain uses the full repository.
    - **Training set strategy:** Since detection runs only on frame 0, each new dataset contributes very few frames. To avoid the original dataset dominating, append frames 0–9 per new dataset (embryos are stationary across 50 s so corrections from frame 0 apply; 10 frames/dataset reaches ~25% new-data share after ~35 datasets). All frames from one dataset are assigned to the same train/test split to prevent leakage between nearly-identical frames. The original training set (3407 frames) should be downsampled to ~500 with `prepare_training_json.py --n_frames 500` once a few new datasets have been appended.
3. Project embryo ROIs to subsequent frames until the roi is classified as hatch
    - `scripts/run_hatch_classifier.py -m run` — runs ResNet-18 hatch classifier on fixed embryo ROIs across all frames; outputs `processing/hatch_frames.json` with per-embryo hatch frame indices
    - `scripts/run_hatch_classifier.py -m validate` — saves `validation/hatch_classification.png`: contact sheet (embryos × 5 frames) centred on each detected hatch frame (green border) or last 5 frames for no-hatch embryos (red border + "no hatch" label)
    - **Speed — coarse-to-fine sampling (`--stride`, default 5):** Instead of classifying every frame, the classifier first samples every `stride`-th frame (coarse pass), then densely classifies a small window `[t_c − 2×stride, t_c + stride + min_run]` around the first coarse positive per embryo (fine pass). With `stride=min_run=5`, any valid run of ≥5 consecutive frames always contains at least one coarse sample, so no real hatch event is missed. For N=3600 frames this reduces classifications from 3600 to ~735 per embryo (~5× speedup). Pass `--stride 1` to restore the original full-scan behaviour.
    - **Performance note (dataset 20260410):** On the first dataset (single-dataset training), the classifier detected 7/7 hatching embryos (100% sensitivity) with 1/2 false positives on non-hatching embryos and a median frame error of 7 frames (~35s). Both failure modes expected to improve with more training data.
4. Manually correct any misclasified hatches. 
    - Errors piped to EMOTILITY_ROOT/training/l1/hatch_classifier.
    - `viewer/annotate_embryos.py` (hatch mode, press 'h') — marks `hatching_at_frame` per embryo
    - After corrections, append the corrected dataset to the central hatch classifier training repository:
      ```
      python scripts/prepare_hatch_training_data.py \
          --data_dir <dataset_root> \
          --out_dir $EMOTILITY_ROOT/training/l1/hatch_classifier \
          [--window 50] [--crop_size 40]
      ```
      Extracts a balanced window of 40×40 crops (up to `--window` frames before and after `hatching_at_frame`) centred on each embryo ROI. Idempotent; provenance tracked in `manifest.csv`. The repository accumulates data across all datasets.
    - Retrain the classifier using accumulated data:
      ```
      python scripts/train_hatch_classifier.py \
          --data_dir $EMOTILITY_ROOT/training/l1/hatch_classifier \
          --out_path $EMOTIVITY_ROOT/models/hatch_classifier/current_model/hatch.pth
      ```
5. Detect larval worms across all frames
    - `scripts/l1_detection.py` (mode: `detect`) — runs Mask R-CNN larva detector over all frames; outputs masks/labels/ROIs to `processing/larval/`
    - **Example (larva):** use `--roi_x 80 --roi_y 80` for the larva detector (the embryo detector uses 40). The checkpoint must be the 2-class larva model trained from `configs/larva_maskrcnn.ini`; older 3-class checkpoints (e.g. `models/scope_0/detection_maskrcnn_l1.pth`) fail with a size mismatch:
      ```
      python scripts/l1_detection.py -m detect --detector larva -d <dataset_root> \
          --model_path $EMOTILITY_ROOT/training/l1/larva_maskrcnn/model/model_weights.pth \
          --roi_x 80 --roi_y 80 --threshold 0.3
      ```
6. Manually identify all frames where larval detections were dropped.
    - `viewer/flag_detections.py` — keyboard-driven frame viewer (j/k navigate, f flag, s save); outputs `processing/flagged_frames.json`
7. For each dropped frame manually annotate the larval ROIs.
    - `viewer/add_detections.py` — draw bounding boxes, brush-edit masks, Otsu auto-threshold; saves to `processing/larval/`
    - After annotations, append the corrected frames to the central training repository:
      ```
      python scripts/append_training_data.py \
          --data_dir <dataset_root> --detector larva \
          --out_dir $EMOTILITY_ROOT/training/larva_maskrcnn \
          --frames <frame_idx ...>   # or --all_frames
      ```
8. Run tracker
    - `scripts/run_l1_tracking.py` — Kalman + Hungarian multi-target tracker; outputs `trajectories.csv`, `skeletons.csv`, `metrics.csv`, `occlusions.csv`
9. Aggregate embryo detections and larval tracks into a coherent worm index.
    - `scripts/aggregate_embryo_tracks.py` — links each embryo to its primary larval track, identifies spurious short tracks produced during hatching, and flags FOV exits/re-entries:
      ```
      python scripts/aggregate_embryo_tracks.py -d <dataset_root> [--dry-run]
          [--match-radius 80] [--hatch-window 50]
          [--min-track-frames 10] [--fov-boundary 50]
      ```
    - Reads: `processing/embryo/hatch_frames.json`, `trajectories_linked.csv`, `metrics_linked.csv`.
    - Writes:
        - `processing/worm_index.csv` — one row per worm: `worm_id, embryo_id, hatch_frame, embryo_cx, embryo_cy, primary_track_id, first_larval_frame, last_larval_frame, left_fov, fov_return, pre_existing, n_spurious_tracks`
        - `processing/worm_tracks.csv` — per-frame trajectory keyed by `worm_id` (spurious tracks excluded): `worm_id, frame_idx, timestamp, cx, cy, speed, occluded`
    - Matching logic: for each embryo with a known hatch frame, candidate tracks are those whose first appearance falls within `--hatch-window` frames. Short tracks (`< --min-track-frames`) near the embryo are labelled spurious. The nearest non-spurious candidate within `--match-radius` is assigned as the primary track. Matching is greedy in hatch-frame order.
    - FOV exits (`left_fov=1`): track's last position within `--fov-boundary` px of image edge. FOV returns (`fov_return=1`): non-frame-0 track whose first position is near the edge.
    - Unmatched tracks (no embryo match) receive `embryo_id=-1`. Pre-existing larvae at frame 0 are flagged `pre_existing=1`.
10. Initialize the dense worm-track array.
    - `scripts/init_worm_tracks.py` — seeds `worm_tracks.npy` from `worm_index.csv` using each worm's `primary_track_id` (or embryo proximity search as fallback), propagating each track through its full contiguous extent:
      ```
      python scripts/init_worm_tracks.py -d <dataset_root> [--window 50] [--match-radius 80]
      ```
    - Writes:
        - `processing/worm_tracks.npy` — dense `(W, T, 3)` float32 array indexed by `(worm_idx, frame_idx)` with values `[track_id, cx, cy]`; `-1` means unassigned
        - `processing/worm_tracks_assigned.csv` — human-readable companion: `worm_id, frame_idx, track_id, cx, cy` (assigned frames only)
    - Use `--overwrite` to replace an existing file.
11. Manually assign and correct tracks per worm.
    - `viewer/assign_worm_tracks.py` — worm-centered OpenCV viewer; cycle through worms and click the correct detection at each frame:
      ```
      python viewer/assign_worm_tracks.py -d <dataset_root> [--start-worm 1]
      ```
    - Key bindings: `h`/`l` prev/next worm (jumps to `first_larval_frame`); `j`/`k` prev/next frame; `J`/`K` ±10 frames; `[`/`]` first/last assigned frame; `{`/`}` larval span; **left-click** assigns clicked track to current worm at current frame; **right-click** clears frame; `f`/`b` fill forward/backward through consecutive frames of the same track; `F` fill both directions; `x` clear frame; `X` clear all for current worm; `u`/`U` undo click/fill; `e` toggle embryo marker (cyan = assigned, red = unassigned); `a` toggle all-worm overlay; `s` save; `q` quit (auto-saves).
    - Output is written directly to `worm_tracks.npy` + companion CSV on save. No upstream files are modified.
    - **Iterative correction:** re-open the viewer at any time to fix errors — no need to rerun upstream steps.
