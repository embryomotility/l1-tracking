"""
Unit tests for tracking.tracker.DetectionParser and KalmanTrack.

Tests cover DetectionParser:
  - empty mask returns no detections
  - single instance: correct label, area, and centroid
  - larva_label filtering excludes non-matching labels
  - larva_label=None parses all non-zero labels
  - skeleton, arc_length, and tips are populated for a non-trivial mask

Tests cover KalmanTrack:
  - predict advances position by velocity
  - update pulls state toward measurement
  - stationary object stays near origin after repeated predict+update
  - predict returns 2-element position array
  - position/velocity properties return correct shapes

Run
---
    pytest unittest/test_tracker.py
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from tracking.tracker import DetectionParser, KalmanTrack, Track, Tracker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rect_mask(
    shape: tuple[int, int],
    r0: int, r1: int, c0: int, c1: int,
) -> np.ndarray:
    """Return a binary mask with a filled rectangle."""
    m = np.zeros(shape, dtype=np.uint8)
    m[r0:r1, c0:c1] = 1
    return m


def _rect_labels(
    shape: tuple[int, int],
    r0: int, r1: int, c0: int, c1: int,
    label: int,
) -> np.ndarray:
    """Return a labels array with a single labeled rectangle."""
    lb = np.zeros(shape, dtype=np.intp)
    lb[r0:r1, c0:c1] = label
    return lb


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_empty_mask_returns_no_detections() -> None:
    """An all-zero mask should produce an empty detection list."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    labels = np.zeros((100, 100), dtype=np.intp)
    parser = DetectionParser(larva_label=None)
    dets = parser.parse_frame(mask, labels)
    assert dets == [], f"Expected [], got {dets}"
    print("PASS test_empty_mask_returns_no_detections")


def test_single_instance_label_area_centroid() -> None:
    """A single rectangle should produce one detection with correct metadata."""
    shape = (100, 100)
    r0, r1, c0, c1 = 10, 30, 20, 25   # 20 rows × 5 cols = 100 pixels
    mask = _rect_mask(shape, r0, r1, c0, c1)
    labels = _rect_labels(shape, r0, r1, c0, c1, label=2)

    parser = DetectionParser(larva_label=2)
    dets = parser.parse_frame(mask, labels)

    assert len(dets) == 1, f"Expected 1 detection, got {len(dets)}"
    d = dets[0]

    assert d["label"] == 2
    assert d["area"] == 100, f"Expected area=100, got {d['area']}"

    expected_cy = (r0 + r1 - 1) / 2   # 19.5
    expected_cx = (c0 + c1 - 1) / 2   # 22.0
    assert abs(d["cy"] - expected_cy) < 0.01, f"cy mismatch: {d['cy']} vs {expected_cy}"
    assert abs(d["cx"] - expected_cx) < 0.01, f"cx mismatch: {d['cx']} vs {expected_cx}"
    print("PASS test_single_instance_label_area_centroid")


def test_larva_label_filter_excludes_other_labels() -> None:
    """Only the label matching larva_label should appear in detections."""
    shape = (100, 100)
    mask = np.zeros(shape, dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.intp)

    # Label 1 = embryo region
    mask[5:15, 5:15] = 1
    labels[5:15, 5:15] = 1

    # Label 2 = larva region (thin rectangle, skeletonizable)
    mask[30:60, 40:45] = 1
    labels[30:60, 40:45] = 2

    parser = DetectionParser(larva_label=2)
    dets = parser.parse_frame(mask, labels)

    assert len(dets) == 1, f"Expected 1 detection, got {len(dets)}"
    assert dets[0]["label"] == 2
    print("PASS test_larva_label_filter_excludes_other_labels")


def test_larva_label_none_returns_all_labels() -> None:
    """larva_label=None should return detections for every non-zero label."""
    shape = (100, 100)
    mask = np.zeros(shape, dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.intp)

    mask[5:15, 5:10] = 1
    labels[5:15, 5:10] = 1

    mask[30:60, 40:45] = 1
    labels[30:60, 40:45] = 2

    parser = DetectionParser(larva_label=None)
    dets = parser.parse_frame(mask, labels)

    assert len(dets) == 2, f"Expected 2 detections, got {len(dets)}"
    returned_labels = {d["label"] for d in dets}
    assert returned_labels == {1, 2}, f"Unexpected labels: {returned_labels}"
    print("PASS test_larva_label_none_returns_all_labels")


def test_skeleton_populated_for_elongated_mask() -> None:
    """An elongated rectangle should produce a non-empty skeleton and arc_length > 0."""
    shape = (100, 100)
    # Tall thin rectangle: 40 rows × 4 cols — clearly skeletonizable
    mask = _rect_mask(shape, 10, 50, 20, 24)
    labels = _rect_labels(shape, 10, 50, 20, 24, label=2)

    parser = DetectionParser(larva_label=2)
    dets = parser.parse_frame(mask, labels)

    assert len(dets) == 1
    d = dets[0]
    assert d["skeleton"].shape[0] > 0, "Expected non-empty skeleton coords"
    assert d["arc_length"] > 0.0, f"Expected arc_length > 0, got {d['arc_length']}"
    tip0, tip1 = d["tips"]
    assert tip0 is not None and tip1 is not None, "Expected both tips to be set"
    assert tip0.shape == (2,) and tip1.shape == (2,)
    print("PASS test_skeleton_populated_for_elongated_mask")


def test_multiple_instances_all_detected() -> None:
    """Multiple non-overlapping instances should each produce one detection."""
    shape = (200, 200)
    mask = np.zeros(shape, dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.intp)

    rects = [
        (10, 50, 10, 14, 2),
        (70, 110, 10, 14, 2),
        (130, 170, 10, 14, 2),
    ]
    for r0, r1, c0, c1, lbl in rects:
        mask[r0:r1, c0:c1] = 1
        labels[r0:r1, c0:c1] = lbl

    # Relabel each as a distinct instance value so they are treated separately
    labels[10:50, 10:14] = 2
    labels[70:110, 10:14] = 3
    labels[130:170, 10:14] = 4

    parser = DetectionParser(larva_label=None)
    dets = parser.parse_frame(mask, labels)

    assert len(dets) == 3, f"Expected 3 detections, got {len(dets)}"
    returned_labels = sorted(d["label"] for d in dets)
    assert returned_labels == [2, 3, 4], f"Unexpected labels: {returned_labels}"
    print("PASS test_multiple_instances_all_detected")


# ---------------------------------------------------------------------------
# KalmanTrack tests
# ---------------------------------------------------------------------------

def test_kalman_predict_advances_position() -> None:
    """After a predict step with nonzero velocity the position should change."""
    kf = KalmanTrack(cx=10.0, cy=20.0, dt=1.0)
    # Manually inject velocity into state
    kf.x[2] = 3.0   # vx
    kf.x[3] = -1.0  # vy
    pos = kf.predict()
    assert abs(pos[0] - 13.0) < 1e-9, f"x after predict: {pos[0]}"
    assert abs(pos[1] - 19.0) < 1e-9, f"y after predict: {pos[1]}"
    print("PASS test_kalman_predict_advances_position")


def test_kalman_predict_returns_2d_array() -> None:
    """predict() must return a shape-(2,) array."""
    kf = KalmanTrack(cx=0.0, cy=0.0)
    pos = kf.predict()
    assert pos.shape == (2,), f"Expected shape (2,), got {pos.shape}"
    print("PASS test_kalman_predict_returns_2d_array")


def test_kalman_update_pulls_toward_measurement() -> None:
    """After update the state should be closer to the measurement than before."""
    kf = KalmanTrack(cx=0.0, cy=0.0, measurement_noise=1.0)
    kf.predict()
    kf.update(cx=10.0, cy=10.0)
    # x[0] and x[1] should have moved toward the measurement
    assert kf.x[0] > 0.0, f"x should move toward 10, got {kf.x[0]}"
    assert kf.x[1] > 0.0, f"y should move toward 10, got {kf.x[1]}"
    print("PASS test_kalman_update_pulls_toward_measurement")


def test_kalman_stationary_object_stays_near_origin() -> None:
    """Repeated predict+update at (0,0) should keep estimated position near (0,0)."""
    kf = KalmanTrack(cx=0.0, cy=0.0, process_noise=0.1, measurement_noise=1.0)
    for _ in range(50):
        kf.predict()
        kf.update(cx=0.0, cy=0.0)
    pos = kf.position
    assert abs(pos[0]) < 0.5, f"x drifted to {pos[0]}"
    assert abs(pos[1]) < 0.5, f"y drifted to {pos[1]}"
    print("PASS test_kalman_stationary_object_stays_near_origin")


def test_kalman_tracks_constant_velocity() -> None:
    """A target moving at constant velocity should be tracked closely."""
    vx, vy = 2.0, 1.0
    kf = KalmanTrack(cx=0.0, cy=0.0, process_noise=1.0, measurement_noise=0.1)
    cx, cy = 0.0, 0.0
    for _ in range(30):
        cx += vx
        cy += vy
        kf.predict()
        kf.update(cx=cx, cy=cy)
    pos = kf.position
    assert abs(pos[0] - cx) < 1.0, f"x tracking error: {abs(pos[0] - cx)}"
    assert abs(pos[1] - cy) < 1.0, f"y tracking error: {abs(pos[1] - cy)}"
    print("PASS test_kalman_tracks_constant_velocity")


def test_kalman_position_velocity_shapes() -> None:
    """position and velocity properties return shape-(2,) arrays."""
    kf = KalmanTrack(cx=5.0, cy=7.0)
    assert kf.position.shape == (2,)
    assert kf.velocity.shape == (2,)
    print("PASS test_kalman_position_velocity_shapes")


# ---------------------------------------------------------------------------
# Tracker (Hungarian + occlusion) tests
# ---------------------------------------------------------------------------

def _make_detection(cx: float, cy: float, area: int = 50) -> dict:
    """Return a minimal detection dict for Tracker tests."""
    return {
        "label": 2,
        "cx": cx,
        "cy": cy,
        "area": area,
        "skeleton": np.empty((0, 2), dtype=np.intp),
        "arc_length": 0.0,
        "tips": (None, None),
    }


def test_tracker_spawns_tracks_for_first_frame() -> None:
    """All detections in the first frame should spawn new tracks."""
    tracker = Tracker(max_dist=50.0, max_missed=2)
    dets = [_make_detection(10.0, 10.0), _make_detection(100.0, 100.0)]
    traj, occ = tracker.update(0, dets)
    assert len(tracker.tracks) == 2, f"Expected 2 tracks, got {len(tracker.tracks)}"
    assert len(traj) == 2
    assert occ == []
    print("PASS test_tracker_spawns_tracks_for_first_frame")


def test_tracker_matches_nearby_detection() -> None:
    """A detection close to a track should update that track, not spawn a new one."""
    tracker = Tracker(max_dist=50.0, max_missed=2)
    tracker.update(0, [_make_detection(50.0, 50.0)])
    initial_id = tracker.tracks[0].track_id

    # Detection moved slightly
    traj, _ = tracker.update(1, [_make_detection(52.0, 51.0)])
    assert len(tracker.tracks) == 1, f"Expected 1 track, got {len(tracker.tracks)}"
    assert tracker.tracks[0].track_id == initial_id, "Track ID should not change on match"
    assert tracker.tracks[0].missed == 0
    print("PASS test_tracker_matches_nearby_detection")


def test_tracker_gates_out_far_detection() -> None:
    """A detection farther than max_dist should spawn a new track, not update the existing one."""
    tracker = Tracker(max_dist=20.0, max_missed=5)
    tracker.update(0, [_make_detection(0.0, 0.0)])
    tracker.update(1, [_make_detection(100.0, 100.0)])
    # Original track should have missed=1 and a new track spawned
    assert len(tracker.tracks) == 2, f"Expected 2 tracks, got {len(tracker.tracks)}"
    missed_counts = [t.missed for t in tracker.tracks]
    assert 1 in missed_counts, f"Expected one track with missed=1, got {missed_counts}"
    print("PASS test_tracker_gates_out_far_detection")


def test_tracker_prunes_after_max_missed() -> None:
    """A track with no detection for max_missed+1 frames should be removed."""
    tracker = Tracker(max_dist=20.0, max_missed=2)
    tracker.update(0, [_make_detection(0.0, 0.0)])
    # Feed empty detection lists for 3 frames
    for frame in range(1, 4):
        tracker.update(frame, [])
    assert len(tracker.tracks) == 0, (
        f"Expected track to be pruned, but {len(tracker.tracks)} remain"
    )
    print("PASS test_tracker_prunes_after_max_missed")


def test_tracker_trajectory_row_keys() -> None:
    """Each trajectory row must contain the required keys."""
    required = {"track_id", "frame_idx", "timestamp", "cx", "cy", "speed", "occluded"}
    tracker = Tracker()
    traj, _ = tracker.update(0, [_make_detection(10.0, 20.0)])
    assert len(traj) == 1
    assert required.issubset(traj[0].keys()), (
        f"Missing keys: {required - traj[0].keys()}"
    )
    print("PASS test_tracker_trajectory_row_keys")


def test_tracker_trajectory_speed_nonnegative() -> None:
    """Speed in trajectory rows must be >= 0."""
    tracker = Tracker()
    tracker.update(0, [_make_detection(0.0, 0.0)])
    traj, _ = tracker.update(1, [_make_detection(3.0, 4.0)])
    for row in traj:
        assert row["speed"] >= 0.0, f"Negative speed: {row['speed']}"
    print("PASS test_tracker_trajectory_speed_nonnegative")


def test_tracker_occluded_flag_set_on_collision() -> None:
    """When a large merged blob is detected near an unmatched track, occluded=True."""
    tracker = Tracker(max_dist=60.0, max_missed=5, area_ratio=1.5)

    # Frame 0: two tracks at (0,0) and (40,0)
    tracker.update(0, [_make_detection(0.0, 0.0, area=50),
                       _make_detection(40.0, 0.0, area=50)])

    # Frame 1: one merged blob at (20,0) with double area — only one detection
    traj, occ = tracker.update(1, [_make_detection(20.0, 0.0, area=120)])

    # An occlusion event should have been recorded
    assert len(occ) >= 1, f"Expected at least one occlusion event, got {occ}"
    ev = occ[0]
    assert "frame_idx" in ev and "timestamp" in ev
    assert "track_ids" in ev and len(ev["track_ids"]) >= 2
    assert "cx" in ev and "cy" in ev
    print("PASS test_tracker_occluded_flag_set_on_collision")


def test_tracker_no_occlusion_for_normal_area() -> None:
    """A matched detection whose area is normal should not trigger an occlusion."""
    tracker = Tracker(max_dist=60.0, max_missed=5, area_ratio=1.5)
    tracker.update(0, [_make_detection(0.0, 0.0, area=50)])
    # Frame 1: same detection, similar area (no second unmatched track present)
    _, occ = tracker.update(1, [_make_detection(2.0, 0.0, area=52)])
    assert occ == [], f"Expected no occlusion events, got {occ}"
    print("PASS test_tracker_no_occlusion_for_normal_area")


def test_tracker_occlusion_row_keys() -> None:
    """Occlusion rows must contain frame_idx, timestamp, track_ids, cx, cy."""
    required = {"frame_idx", "timestamp", "track_ids", "cx", "cy"}
    tracker = Tracker(max_dist=60.0, max_missed=5, area_ratio=1.5)
    tracker.update(0, [_make_detection(0.0, 0.0, area=50),
                       _make_detection(40.0, 0.0, area=50)])
    _, occ = tracker.update(1, [_make_detection(20.0, 0.0, area=120)])
    if occ:
        assert required.issubset(occ[0].keys()), (
            f"Missing keys: {required - occ[0].keys()}"
        )
    print("PASS test_tracker_occlusion_row_keys")


def test_tracker_predicted_through_occlusion() -> None:
    """An occluded track should persist in the trajectory (Kalman continues predicting)."""
    tracker = Tracker(max_dist=60.0, max_missed=5, area_ratio=1.5)
    tracker.update(0, [_make_detection(0.0, 0.0, area=50),
                       _make_detection(40.0, 0.0, area=50)])
    traj, occ = tracker.update(1, [_make_detection(20.0, 0.0, area=120)])

    # Both tracks should still be active (not pruned)
    assert len(tracker.tracks) == 2, (
        f"Expected 2 tracks to survive occlusion, got {len(tracker.tracks)}"
    )
    # At least one trajectory row should have occluded=True
    occluded_rows = [r for r in traj if r["occluded"]]
    assert len(occluded_rows) >= 1, "Expected at least one occluded row in trajectory"
    print("PASS test_tracker_predicted_through_occlusion")


def test_tracker_occluded_not_pruned_at_max_missed() -> None:
    """Occluded tracks should survive max_missed empty frames without being pruned."""
    tracker = Tracker(max_dist=60.0, max_missed=3, area_ratio=1.5)

    # Frame 0: two tracks side by side.
    tracker.update(0, [_make_detection(0.0, 0.0, area=50),
                       _make_detection(40.0, 0.0, area=50)])

    # Frame 1: one large merged blob — one track absorbs it; nearby unmatched
    # track is flagged occluded by step 5.
    tracker.update(1, [_make_detection(20.0, 0.0, area=120)])

    # Confirm at least one track is occluded.
    occluded = [t for t in tracker.tracks if t.occluded]
    assert len(occluded) >= 1, "Expected at least one occluded track after merged blob"

    # Feed max_missed + 1 empty frames.  Without the fix, occluded tracks would
    # accumulate missed counts and be pruned.  With the fix they use a separate
    # occluded_missed counter (3× budget) and should survive.
    for frame in range(2, 2 + tracker.max_missed + 1):
        tracker.update(frame, [])

    assert len(tracker.tracks) >= 1, (
        "Occluded track should not be pruned after max_missed empty frames"
    )
    print("PASS test_tracker_occluded_not_pruned_at_max_missed")


def test_tracker_unmatched_large_blob_marks_tracks_occluded() -> None:
    """An unmatched large detection should flag nearby tracks as occluded (step 5b)."""
    tracker = Tracker(max_dist=60.0, max_missed=5, area_ratio=1.5)

    # Frame 0: two tracks at the flanks.
    tracker.update(0, [_make_detection(0.0, 0.0, area=50),
                       _make_detection(50.0, 0.0, area=50)])

    # Frame 1: three detections.  The two outer ones match the existing tracks,
    # leaving the large central blob unmatched.  Step 5b should detect it.
    traj, occ = tracker.update(1, [
        _make_detection(0.0, 0.0, area=50),    # matches track A
        _make_detection(50.0, 0.0, area=50),   # matches track B
        _make_detection(25.0, 0.0, area=200),  # unmatched, large — step 5b
    ])

    assert len(occ) >= 1, (
        f"Expected occlusion event from unmatched large blob, got {occ}"
    )
    occluded = [t for t in tracker.tracks if t.occluded]
    assert len(occluded) >= 2, (
        f"Expected both original tracks occluded via step 5b, got {len(occluded)}"
    )
    print("PASS test_tracker_unmatched_large_blob_marks_tracks_occluded")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_empty_mask_returns_no_detections()
    test_single_instance_label_area_centroid()
    test_larva_label_filter_excludes_other_labels()
    test_larva_label_none_returns_all_labels()
    test_skeleton_populated_for_elongated_mask()
    test_multiple_instances_all_detected()
    test_kalman_predict_advances_position()
    test_kalman_predict_returns_2d_array()
    test_kalman_update_pulls_toward_measurement()
    test_kalman_stationary_object_stays_near_origin()
    test_kalman_tracks_constant_velocity()
    test_kalman_position_velocity_shapes()
    test_tracker_spawns_tracks_for_first_frame()
    test_tracker_matches_nearby_detection()
    test_tracker_gates_out_far_detection()
    test_tracker_prunes_after_max_missed()
    test_tracker_trajectory_row_keys()
    test_tracker_trajectory_speed_nonnegative()
    test_tracker_occluded_flag_set_on_collision()
    test_tracker_no_occlusion_for_normal_area()
    test_tracker_occlusion_row_keys()
    test_tracker_predicted_through_occlusion()
    test_tracker_occluded_not_pruned_at_max_missed()
    test_tracker_unmatched_large_blob_marks_tracks_occluded()
    print("\nAll tests passed.")
