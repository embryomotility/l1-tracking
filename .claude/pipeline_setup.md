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
    - `scripts/l1_detection.py` (mode: `validate_once`) — overlays saved ROI boxes on frame 0 and writes `validation/embryo_detection_frame0.png` for visual QC
2. Manually correct any detection errors in the first frame. 
    - Errors piped to EMOTILITY_ROOT/training/l1/embryo_maskrcnn.
    - `viewer/annotate_embryos.py` — interactive click-to-place ROI tool; saves corrected rois/masks/labels to `processing/embryo/`
3. Project embryo ROIs to subsequent frames until the roi is classified as hatch
    - `scripts/run_hatch_classifier.py` — runs ResNet-18 hatch classifier on fixed embryo ROIs across all frames; outputs `processing/hatch_frames.json` with per-embryo hatch frame indices
4. Manually correct any misclasified hatches. 
    - Errors piped to EMOTILITY_ROOT/training/l1/hatch_classifier.
    - `viewer/annotate_embryos.py` (hatch mode, press 'h') — marks `hatching_at_frame` per embryo
5. Detect larval worms across all frames
    - `scripts/l1_detection.py` (mode: `detect`) — runs Mask R-CNN larva detector over all frames; outputs masks/labels/ROIs to `processing/larval/`
6. Manually identify all frames where larval detections were dropped.
    - `viewer/flag_detections.py` — keyboard-driven frame viewer (j/k navigate, f flag, s save); outputs `processing/flagged_frames.json`
7. For each dropped frame manually annotate the larval ROIs.
    - Errors piped to EMOTILITY_ROOT/training/l1/larva_maskrcnn.
    - `viewer/add_detections.py` — draw bounding boxes, brush-edit masks, Otsu auto-threshold; saves to `processing/larval/`
8. Run tracker
    - `scripts/run_l1_tracking.py` — Kalman + Hungarian multi-target tracker; outputs `trajectories.csv`, `skeletons.csv`, `metrics.csv`, `occlusions.csv`
9. Manually correction linked detections. 
    - Errors piped to EMOTILITY_ROOT/training/l1/mlp_tracker
    - `viewer/tracks.py` — OpenCV viewer for QC of tracker output
