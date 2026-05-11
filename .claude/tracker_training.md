# Plan: Training Data Collection from Manual Worm Track Assignments

## Context

`assign_worm_tracks.py` produces manual ground truth: for each worm at each frame, the correct detection (track_id, cx, cy). This is stored in `worm_tracks.npy` (W×T×3) and `worm_tracks_assigned.csv`. The goal is to use these assignments as supervision to train a model that improves tracking — specifically the **identity assignment** step where the current Kalman+Hungarian approach fails (track fragmentation, identity swaps, re-identification after gaps).

## Training Task

**Assignment scoring**: given a query worm's recent state (position history + last appearance) and a candidate detection in the next frame, predict a match probability in [0,1]. At inference time, the full (worm × detection) cost matrix is filled by the model and passed to Hungarian assignment — a direct drop-in replacement for the Euclidean distance matrix.

This is preferred over appearance embedding (metric learning is harder to tune and integrate) and trajectory prediction (position models already exist; the failure is identity, not position).

---

## Step 1 — `scripts/extract_tracking_training_data.py`

Offline script. Reads manual assignments + image data → writes HDF5 training dataset.

### Training example fields

| Field | Shape | Source |
|-------|-------|--------|
| `patches` | (N, 64, 64) uint8 | 64×64 BF crop centered on candidate detection |
| `features` | (N, 8) float32 | geometric features (see below) |
| `labels` | (N,) int8 | 1=correct match, 0=wrong |
| `metadata` | (N,) compound | worm_id, frame_idx, track_id, is_correct |

**Geometric features (8 floats):**
- `det_cx, det_cy` — candidate detection centroid
- `pred_cx, pred_cy` — worm's predicted position (last-5-frame velocity extrapolation)
- `dist_to_pred` — Euclidean distance: candidate vs predicted position
- `det_arc_length` — skeleton arc length of candidate detection
- `worm_mean_arc` — rolling mean arc length for this worm (last 20 assigned frames)
- `area_ratio` — candidate area / worm rolling mean area

### Positive examples
For each row in `worm_tracks_assigned.csv`: the detection whose centroid is within 5 px of the stored (cx, cy) is the positive (1 per worm per frame).

### Negative examples
All other detections at the same frame for the same worm (~4–5 per frame). Additionally, at frames where multiple worms are simultaneously assigned, use each worm's correct detection as a hard negative for other worms.

### Output
`<out_dir>/tracking_training_data.h5` — chunked HDF5 (chunk=256), compressed. Estimated ~25k examples (1 positive + ~4.6 negatives per worm-frame, across ~22k assigned worm-frames).

### Script interface
```
python scripts/extract_tracking_training_data.py \
  -d <data_dir> --out-dir <out_dir> \
  [--crop-size 64] [--history-len 10] [--vel-history 5] [--cross-worm-neg]
```

### Reuse
- `path_*` helpers from `tracking/aux.py` — all file paths
- `NDTiffGrid` + `FrameReader` from `viewer/tracks.py` — image loading
- `DetectionParser.parse_frame_json` from `tracking/tracker.py` — detection loading
- `_crop_padded` pattern from `scripts/prepare_hatch_classifier_data.py` — crop extraction

---

## Step 2 — Geometric-only Baseline (Logistic Regression)

Before building the full model, train a logistic regression on the 8 geometric features to establish a floor. Expected: distance-to-predicted-position + arc_length ratio should already achieve >80% pairwise accuracy. This validates the feature design and confirms whether image crops add meaningful signal.

---

## Step 3 — `scripts/train_worm_matcher.py` (WormMatchNet)

Two-stream PyTorch network trained on the HDF5 dataset.

### Architecture

**Appearance stream**: shared-weight ResNet-18 backbone (pretrained ImageNet, as in `HatchClassifier`). Encode both the worm's last-assigned-frame crop AND the candidate detection crop → each 512-d → concatenate → 1024-d.

**Geometric stream**: 3-layer MLP: 8 → 64 → 64 → 64, ReLU activations.

**Fusion head**: concat(1024, 64) → Linear(256) → ReLU → Dropout(0.3) → Linear(1) → Sigmoid.

**Loss**: binary cross-entropy with positive class weight = 4.6 (inverse class frequency).

**Augmentation**: independent random H/V flip of both crops during training; no augmentation of geometric features.

**Training schedule** (mirrors `train_hatch_classifier.py`):
- Stage 1 (20 epochs, lr=1e-3): freeze ResNet-18; train MLP + fusion only
- Stage 2 (40 epochs, lr=1e-4): unfreeze all; full fine-tune

---

## Step 4 — Integration into `Tracker`

**File**: `tracking/tracker.py`

### A. Hybrid cost matrix (immediate gain)
Replace overlap-area cost in `Tracker.update()` step 2 with:
```
cost[i, j] = alpha * dist_cost[i, j] + (1 - alpha) * (1 - model_score[i, j])
```
Start with `alpha=0.3`. Run batched forward pass over all (track × detection) pairs per frame (~50 pairs → negligible inference cost). Add `scorer=None` parameter to `Tracker.__init__` so existing behavior is preserved when model is unavailable.

### B. Re-ID graveyard (core fragmentation fix)
When a track is pruned from `self.tracks`, move it to a `graveyard` deque with TTL=50 frames. After normal Hungarian, run a second pass: for each unmatched detection, query WormMatchNet against all graveyard tracks; if score > 0.7, resurrect the track with its original `track_id`. This directly prevents the identity fragmentation that causes track ID changes after brief occlusions.

---

## Critical Files

| File | Role |
|------|------|
| `tracking/tracker.py` | Integration target: cost matrix + graveyard |
| `tracking/aux.py` | Path helpers to reuse in extraction script |
| `tracking/detection.py` | `DetectionParser`, `decode_masks` |
| `viewer/tracks.py` | `FrameReader`, `_load_detections` patterns |
| `scripts/train_hatch_classifier.py` | Training loop pattern to replicate |
| `scripts/prepare_hatch_classifier_data.py` | Crop extraction pattern to replicate |
| `viewer/assign_worm_tracks.py` | Reference for worm_tracks.npy data access |

---

## Verification

1. Run extraction script on existing `/mnt/bigd1` dataset; inspect HDF5 to confirm class balance (~1:4.6 pos:neg), crop quality, and feature distributions.
2. Train logistic regression baseline; target >80% pairwise accuracy on held-out frames.
3. Train WormMatchNet; compare validation AUC vs baseline.
4. Run tracker on a held-out experiment with `scorer=WormMatchNet` vs without; compare track fragmentation rate (number of new track IDs per worm across the experiment).
