# l1-tracking
Analysis pipeline for tracking of larval behavior post hatch.

## Modules

### `tracking/skeletonizer`

Skeletonizes larval instance masks. Entry points:

- **`skeletonize_instance(binary_mask)`** — skeletonizes a single 2-D binary
  mask. Returns an ordered coordinate array (tip-to-tip), arc length in
  pixels, and the two tip positions.
- **`skeletonize_mask(mask, labels)`** — applies `skeletonize_instance` to
  every non-zero label in a frame's label array. Returns a dict keyed by
  label value.

- **`skeletonize_rois(rois)`** — applies `skeletonize_instance` to a
  pre-cropped stack of shape `[num_rois, H, W]`. Skips label extraction and
  operates on the smallest possible patch; preferred entry point for pipeline
  use where masks are already cropped to 80×80 ROIs.

**Algorithm:** Zhang-Suen morphological thinning (vectorised numpy
implementation; no scikit-image dependency). Endpoint pixels — those with
exactly one 8-connected skeleton neighbor — are identified as the worm's body
tips. The skeleton is ordered tip-to-tip via a greedy 8-connected neighbor
walk (O(N)) so successive coordinates are spatially contiguous. Each instance
is cropped to its bounding box before thinning, keeping all operations on the
smallest possible patch regardless of frame size.

**Dependencies:** `numpy`.

### Skeletonizer test

```bash
python tracking/skeletonizer/test.py
```

Generates 5 independent trials. Each trial places 8–12 randomly positioned
and oriented thin rectangles (worm-like objects, ≤ 80×80 px bounding box) on
a 2000×2000 canvas, runs the skeletonizer, and saves a side-by-side figure
(original mask | skeleton overlay with tips) to:

```
validation/skeletons/trial_{01..05}.png
```

To write outputs to a specific data root:

```python
from tracking.skeletonizer.test import main
main(dir_data="/path/to/data_root")
```

### `tracking/tracker`

Detection parsing for multi-frame larval tracking.

- **`DetectionParser(larva_label=2)`** — parses a frame's mask and labels arrays
  into a list of detection dicts. Pass `larva_label=None` to parse all non-zero
  labels; otherwise only instances matching `larva_label` are returned.
- **`DetectionParser.parse_frame(mask, labels)`** — converts each qualifying
  non-zero label into a detection dict with keys:
  `label`, `cx`, `cy`, `area`, `skeleton`, `arc_length`, `tips`.

- **`KalmanTrack(cx, cy, dt, process_noise, measurement_noise)`** — single-target
  constant-velocity Kalman filter with 4-state vector `[x, y, vx, vy]`. One
  instance is held per active track.
  - **`predict()`** — propagates state one frame forward using the transition
    matrix `F`; returns predicted position `[x, y]`.
  - **`update(cx, cy)`** — corrects the state with a position measurement using
    the standard Kalman gain equations.
  - **`position`** / **`velocity`** — read-only properties returning the current
    estimated `[x, y]` and `[vx, vy]`.

  Process noise uses an acceleration-as-noise model; measurement noise is
  isotropic. Both are tunable via scalar multipliers at construction.

- **`Track`** — dataclass wrapping a `KalmanTrack` with book-keeping fields:
  `track_id`, `missed` (consecutive missed frames), `occluded` flag, and a
  rolling `area_history` deque used for collision detection.

- **`Tracker(max_dist, max_missed, area_ratio, dt, process_noise, measurement_noise, area_history_len)`** —
  multi-target manager. Call `update(frame_idx, detections)` each frame.

  **Per-frame steps:**
  1. Predict all active tracks one step forward.
  2. Build a Euclidean distance cost matrix (tracks × detections).
  3. Solve with `scipy.optimize.linear_sum_assignment`; gate out assignments
     exceeding `max_dist`.
  4. Update matched tracks (Kalman correction + area history).
  5. **Occlusion detection** — for each matched detection whose area exceeds
     `area_ratio × track rolling mean area`, any unmatched tracks within
     `max_dist` are flagged `occluded=True` and an occlusion record is emitted.
  6. Increment miss counters for unmatched tracks; prune after `max_missed`.
  7. Spawn new tracks for unmatched detections.

  **Returns** `(trajectory_rows, occlusion_rows)` per frame:

  | Output | Keys |
  |--------|------|
  | `trajectory_rows` | `track_id`, `frame_idx`, `timestamp`, `cx`, `cy`, `speed`, `occluded` |
  | `occlusion_rows` | `frame_idx`, `timestamp`, `track_ids`, `cx`, `cy` |

  Occluded tracks remain active; the Kalman filter continues predicting through
  the occlusion so identity is maintained at re-emergence.

**Key parameters:** `--max-dist` (assignment gate, px), `--max-missed` (dropout
tolerance, frames), `--area-ratio` (occlusion sensitivity).

**Dependencies:** `numpy`, `scipy`, `tracking.skeletonizer`.

## Testing

Unit tests use pytest and live in `unittest/`:

```bash
pytest unittest/
```

### Integration test — synthetic tracking

`unittest/test_tracker_integration.py` generates fully synthetic data (10 larvae, 100 frames, 500×500 arena) and validates the end-to-end pipeline:

| Test | What it checks |
|------|----------------|
| `test_track_count` | Exactly 10 active tracks every frame after warmup |
| `test_identity_continuity` | Each GT larva maps to exactly one tracker ID throughout |
| `test_positional_accuracy` | Mean centroid error per track < 8 px |
| `test_skeleton_populated_for_all_detections` | Non-empty skeleton and arc_length on every detection |

### Visual validation

`test/visual_synthetic.py` runs the same synthetic pipeline and renders an annotated movie:

```bash
python test/visual_synthetic.py [--output validation/synthetic_tracking.mp4]
```

Each frame shows:
- Grayscale larva masks (white blobs)
- Tracker centroid dots and ID labels (color-coded by track ID, consistent across frames)
- Cyan skeleton polylines
- White `+` ground-truth markers
- Per-track centroid tails (last 15 frames)

Output is written to `validation/synthetic_tracking.mp4` (requires ffmpeg; falls back to `.gif` via imageio if unavailable).
