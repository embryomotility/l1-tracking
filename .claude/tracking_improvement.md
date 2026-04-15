# L1 Tracking Improvement Log

## Problem
Running the tracker on a 3600-frame dataset (8–12 worms, 5 s/frame) produced 456 tracks instead of ~10. Over 56% of tracks were < 10 frames. The spike at exactly 6 frames (= `max_missed + 1`) was the key diagnostic: detections drop out for ≥ 5 consecutive frames repeatedly.

## Attempted fixes (2026-04-15)

### Changes made
| Change | Rationale |
|--------|-----------|
| `max_missed` default 5 → 15 | 75 s gap tolerance at 5 s/frame |
| Separate `occluded_missed` counter for occluded tracks (3× budget) | Occluded tracks were dying as fast as lost ones |
| Step 5b: large unmatched blobs also trigger occlusion flags | Merged blobs not assigned to any track left nearby tracks unflagged |
| Optional `area_weight` penalty in cost matrix (default 0.0) | Soft bias against area-mismatched assignments |

### Result
**Not a meaningful improvement.** Track fragmentation persisted at similar levels.

## Diagnosis: likely root cause is detection quality, not the tracker

The tracker can only maintain identity through gaps that the detector creates. If the ML model fails to detect a worm for > `max_missed` consecutive frames at any frame rate, no tracker parameter can bridge that gap without a re-identification mechanism.

Evidence pointing to the detector:
- Track lengths cluster at 6–10 frames regardless of `max_missed` value, suggesting the gaps are longer than the tolerance, not just slightly over it
- Only 3 occlusion events in 3600 frames for 8–12 worms — occlusion is not the primary fragmentation driver
- The pattern (spawn → immediate loss → respawn) is consistent with sporadic detection, not assignment failure

## What to try next

### 1. Diagnose detection coverage
Before tuning the tracker further, quantify how often the detector actually fires per worm per frame:
- For a handful of manually identified worm tracks, count frames where a detection falls within ~30 px of the known position
- If coverage is < 80%, the detector needs improvement or more training data

### 2. Re-identification (re-ID) on spawn
When a new detection appears within `max_dist` of a recently-pruned track's last known position, re-use the old track ID instead of spawning a new one. This would bridge gaps longer than `max_missed` without requiring continuous detections.

```python
# Sketch: in step 8, before spawning
# Maintain a short-lived "graveyard" of recently pruned tracks (last position + track_id)
# If unmatched detection is close to a graveyard entry, resurrect that track
```

### 3. Longer-range assignment with appearance features
If gap bridging is needed across many frames, a two-stage approach (frame-to-frame Kalman + longer-range re-ID by area/skeleton similarity) handles intermittent detectors better than a single-stage tracker with high `max_missed`.

### 4. Improve detector
If detection coverage is the bottleneck, training more data or lowering the confidence threshold in `l1_detection.py` (`--threshold`, default 0.5) may surface more true positives.
