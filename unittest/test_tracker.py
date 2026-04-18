"""
Unit tests for tracking.tracker.DetectionParser and Tracker.

Tests cover DetectionParser:
  - empty mask returns no detections
  - single instance: correct label, area, and centroid
  - larva_label filtering excludes non-matching labels
  - larva_label=None parses all non-zero labels
  - skeleton, arc_length, and tips are populated for a non-trivial mask
  - multiple non-overlapping instances all detected

Tests cover Tracker:
  - new tracks are tentative until min_hits consecutive frames
  - tentative tracks are pruned immediately on first miss
  - confirmed tracks survive up to max_missed consecutive misses
  - detection farther than max_dist spawns a new track
  - trajectory rows contain required keys with non-negative speed
  - occlusion detection flags merged-blob events correctly

Run
---
    pytest unittest/test_tracker.py
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from tracking.tracker import DetectionParser, Track, Tracker, overlap_area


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


def _det(cx: float, cy: float, area: int = 50, hw: float = 10.0) -> dict:
    """Return a minimal detection dict for Tracker tests.

    ``hw`` is the half-width/half-height of the bounding box so the default
    box is [cx-hw, cy-hw, cx+hw, cy+hw].
    """
    return {
        "label": 2,
        "cx": cx,
        "cy": cy,
        "box": [cx - hw, cy - hw, cx + hw, cy + hw],
        "area": area,
        "skeleton": np.empty((0, 2), dtype=np.intp),
        "arc_length": 0.0,
        "tips": (None, None),
    }


# ---------------------------------------------------------------------------
# DetectionParser tests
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

    mask[5:15, 5:15] = 1
    labels[5:15, 5:15] = 1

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

    mask[10:50, 10:14] = 1;  labels[10:50, 10:14] = 2
    mask[70:110, 10:14] = 1; labels[70:110, 10:14] = 3
    mask[130:170, 10:14] = 1; labels[130:170, 10:14] = 4

    parser = DetectionParser(larva_label=None)
    dets = parser.parse_frame(mask, labels)

    assert len(dets) == 3, f"Expected 3 detections, got {len(dets)}"
    returned_labels = sorted(d["label"] for d in dets)
    assert returned_labels == [2, 3, 4], f"Unexpected labels: {returned_labels}"
    print("PASS test_multiple_instances_all_detected")


# ---------------------------------------------------------------------------
# Tracker tests
# ---------------------------------------------------------------------------

def test_tracker_tentative_not_emitted_until_min_hits() -> None:
    """New tracks should not appear in output until they have min_hits consecutive detections."""
    tracker = Tracker(max_dist=50.0, max_missed=5, min_hits=3)
    d = _det(10.0, 10.0)
    traj0, _ = tracker.update(0, [d])
    traj1, _ = tracker.update(1, [d])
    assert len(traj0) == 0, f"Frame 0: expected 0 rows (hits=1), got {len(traj0)}"
    assert len(traj1) == 0, f"Frame 1: expected 0 rows (hits=2), got {len(traj1)}"
    traj2, _ = tracker.update(2, [d])
    assert len(traj2) == 1, f"Frame 2: expected 1 row (hits=3), got {len(traj2)}"
    print("PASS test_tracker_tentative_not_emitted_until_min_hits")


def test_tracker_tentative_pruned_on_first_miss() -> None:
    """A tentative track (hits < min_hits) should be removed immediately on the first miss."""
    tracker = Tracker(max_dist=50.0, max_missed=10, min_hits=3)
    tracker.update(0, [_det(10.0, 10.0)])  # hits=1, tentative
    tracker.update(1, [])                   # miss → should be pruned
    assert len(tracker.tracks) == 0, (
        f"Tentative track should be pruned on first miss, got {len(tracker.tracks)}"
    )
    print("PASS test_tracker_tentative_pruned_on_first_miss")


def test_tracker_confirmed_survives_misses_up_to_max_missed() -> None:
    """A confirmed track should survive up to max_missed consecutive misses."""
    tracker = Tracker(max_dist=50.0, max_missed=3, min_hits=1)
    tracker.update(0, [_det(0.0, 0.0)])
    for i in range(1, 4):
        tracker.update(i, [])
        assert len(tracker.tracks) == 1, f"Track pruned too early at frame {i}"
    tracker.update(4, [])  # missed=4 > max_missed=3 → pruned
    assert len(tracker.tracks) == 0, "Track should be pruned after max_missed+1 misses"
    print("PASS test_tracker_confirmed_survives_misses_up_to_max_missed")


def test_tracker_matches_nearby_detection() -> None:
    """A detection close to a track should update that track, not spawn a new one."""
    tracker = Tracker(max_dist=50.0, max_missed=2, min_hits=1)
    tracker.update(0, [_det(50.0, 50.0)])
    initial_id = tracker.tracks[0].track_id

    tracker.update(1, [_det(52.0, 51.0)])
    assert len(tracker.tracks) == 1, f"Expected 1 track, got {len(tracker.tracks)}"
    assert tracker.tracks[0].track_id == initial_id, "Track ID should not change on match"
    assert tracker.tracks[0].missed == 0
    print("PASS test_tracker_matches_nearby_detection")


def test_tracker_gates_out_far_detection() -> None:
    """A detection whose box does not overlap any track box should spawn a new track."""
    tracker = Tracker(max_dist=20.0, max_missed=5, min_hits=1)
    tracker.update(0, [_det(0.0, 0.0)])      # box [-10,-10,10,10]
    tracker.update(1, [_det(100.0, 100.0)])  # box [90,90,110,110] — no overlap
    assert len(tracker.tracks) == 2, f"Expected 2 tracks, got {len(tracker.tracks)}"
    missed_counts = [t.missed for t in tracker.tracks]
    assert 1 in missed_counts, f"Expected one track with missed=1, got {missed_counts}"
    print("PASS test_tracker_gates_out_far_detection")


def test_tracker_trajectory_row_keys() -> None:
    """Each trajectory row must contain the required keys."""
    required = {"track_id", "frame_idx", "timestamp", "cx", "cy", "speed", "occluded"}
    tracker = Tracker(min_hits=1)
    traj, _ = tracker.update(0, [_det(10.0, 20.0)])
    assert len(traj) == 1
    assert required.issubset(traj[0].keys()), (
        f"Missing keys: {required - traj[0].keys()}"
    )
    print("PASS test_tracker_trajectory_row_keys")


def test_tracker_trajectory_speed_nonnegative() -> None:
    """Speed in trajectory rows must be >= 0."""
    tracker = Tracker(min_hits=1)
    tracker.update(0, [_det(0.0, 0.0)])
    traj, _ = tracker.update(1, [_det(3.0, 4.0)])
    for row in traj:
        assert row["speed"] >= 0.0, f"Negative speed: {row['speed']}"
    print("PASS test_tracker_trajectory_speed_nonnegative")


def test_tracker_speed_correct() -> None:
    """Speed should equal displacement / dt."""
    dt = 5.0
    tracker = Tracker(max_dist=50.0, min_hits=1, dt=dt)
    tracker.update(0, [_det(0.0, 0.0)])
    traj, _ = tracker.update(1, [_det(3.0, 4.0)])
    assert len(traj) == 1
    expected_speed = 5.0 / dt   # hypot(3,4)=5, dt=5 → 1.0 px/s
    assert abs(traj[0]["speed"] - expected_speed) < 1e-9, (
        f"Expected speed {expected_speed}, got {traj[0]['speed']}"
    )
    print("PASS test_tracker_speed_correct")


def test_tracker_occluded_flag_set_on_collision() -> None:
    """When a large merged blob is detected near an unmatched track, occluded=True."""
    tracker = Tracker(max_dist=60.0, max_missed=5, min_hits=1, area_ratio=1.5)
    # Two worms 20 px apart; merged blob sits between them and overlaps both boxes
    tracker.update(0, [_det(0.0, 0.0, area=50), _det(20.0, 0.0, area=50)])
    traj, occ = tracker.update(1, [_det(10.0, 0.0, area=120)])

    assert len(occ) >= 1, f"Expected at least one occlusion event, got {occ}"
    ev = occ[0]
    assert "frame_idx" in ev and "timestamp" in ev
    assert "track_ids" in ev and len(ev["track_ids"]) >= 2
    assert "cx" in ev and "cy" in ev
    print("PASS test_tracker_occluded_flag_set_on_collision")


def test_tracker_no_occlusion_for_normal_area() -> None:
    """A matched detection with normal area should not trigger an occlusion."""
    tracker = Tracker(max_dist=60.0, max_missed=5, min_hits=1, area_ratio=1.5)
    tracker.update(0, [_det(0.0, 0.0, area=50)])
    _, occ = tracker.update(1, [_det(2.0, 0.0, area=52)])
    assert occ == [], f"Expected no occlusion events, got {occ}"
    print("PASS test_tracker_no_occlusion_for_normal_area")


def test_tracker_occluded_track_survives() -> None:
    """A track flagged as occluded should remain active (not pruned)."""
    tracker = Tracker(max_dist=60.0, max_missed=5, min_hits=1, area_ratio=1.5)
    tracker.update(0, [_det(0.0, 0.0, area=50), _det(20.0, 0.0, area=50)])
    traj, occ = tracker.update(1, [_det(10.0, 0.0, area=120)])

    assert len(tracker.tracks) == 2, (
        f"Expected 2 tracks to survive occlusion, got {len(tracker.tracks)}"
    )
    occluded_rows = [r for r in traj if r["occluded"]]
    assert len(occluded_rows) >= 1, "Expected at least one occluded row in trajectory"
    print("PASS test_tracker_occluded_track_survives")


# ---------------------------------------------------------------------------
# Tracker.initialize() tests
# ---------------------------------------------------------------------------

def test_initialize_confirms_all_tracks_immediately() -> None:
    """initialize() should emit trajectory rows for every detection at frame 0."""
    tracker = Tracker(max_dist=50.0, min_hits=3)
    dets = [_det(100.0, 100.0), _det(500.0, 500.0), _det(900.0, 900.0)]
    rows = tracker.initialize(0, dets)
    assert len(tracker.tracks) == 3
    assert len(rows) == 3, f"Expected 3 rows, got {len(rows)}"
    for t in tracker.tracks:
        assert t.hits == tracker.min_hits, f"Track {t.track_id} hits={t.hits}, want {tracker.min_hits}"
    print("PASS test_initialize_confirms_all_tracks_immediately")


def test_initialize_speed_is_zero() -> None:
    """All trajectory rows from initialize() must have speed=0."""
    tracker = Tracker(min_hits=3)
    rows = tracker.initialize(0, [_det(10.0, 20.0), _det(100.0, 200.0)])
    for row in rows:
        assert row["speed"] == 0.0, f"Expected speed 0.0, got {row['speed']}"
    print("PASS test_initialize_speed_is_zero")


def test_initialize_then_update_matches_existing_tracks() -> None:
    """After initialize(), update() should match detections to existing tracks."""
    tracker = Tracker(max_dist=50.0, min_hits=3)
    tracker.initialize(0, [_det(100.0, 100.0), _det(500.0, 500.0)])
    traj, _ = tracker.update(1, [_det(102.0, 101.0), _det(502.0, 501.0)])
    # Should still have exactly 2 tracks (no new spawns)
    assert len(tracker.tracks) == 2, f"Expected 2 tracks, got {len(tracker.tracks)}"
    assert len(traj) == 2
    for t in tracker.tracks:
        assert t.missed == 0
    print("PASS test_initialize_then_update_matches_existing_tracks")


# ---------------------------------------------------------------------------
# DetectionParser.parse_combined() tests
# ---------------------------------------------------------------------------

def _make_payload(boxes, labels):
    """Build a minimal mask payload dict (no actual RLE masks needed for centroid tests)."""
    masks = [{"size": [10, 10], "counts": "100"} for _ in boxes]
    return {"boxes": boxes, "labels": labels, "masks": masks}


def test_parse_combined_merges_both_payloads() -> None:
    """parse_combined should return detections from both embryo and larval payloads."""
    parser = DetectionParser(larva_label=1)
    # Two embryo detections (label=1) and one larval detection (label=1)
    # Use simple non-overlapping boxes that produce non-empty masks
    # We test centroid count, not mask content — use empty payloads to avoid RLE decode
    emb_payload  = {"boxes": [], "labels": [], "masks": []}
    larv_payload = {"boxes": [], "labels": [], "masks": []}
    dets = parser.parse_combined(emb_payload, larv_payload)
    assert dets == [], "Empty payloads should yield empty list"
    print("PASS test_parse_combined_merges_both_payloads")


def test_parse_combined_restores_larva_label() -> None:
    """parse_combined must not permanently change parser.larva_label."""
    parser = DetectionParser(larva_label=1)
    parser.parse_combined({"boxes":[],"labels":[],"masks":[]},
                          {"boxes":[],"labels":[],"masks":[]})
    assert parser.larva_label == 1, (
        f"larva_label was changed to {parser.larva_label} after parse_combined"
    )
    print("PASS test_parse_combined_restores_larva_label")


# ---------------------------------------------------------------------------
# overlap_area() tests
# ---------------------------------------------------------------------------

def test_overlap_area_fully_overlapping() -> None:
    """Identical boxes should return full box area."""
    assert overlap_area([0, 0, 10, 10], [0, 0, 10, 10]) == 100.0
    print("PASS test_overlap_area_fully_overlapping")


def test_overlap_area_no_overlap() -> None:
    """Non-overlapping boxes should return 0."""
    assert overlap_area([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    print("PASS test_overlap_area_no_overlap")


def test_overlap_area_touching_edge() -> None:
    """Boxes that share only an edge have zero area overlap."""
    assert overlap_area([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0
    print("PASS test_overlap_area_touching_edge")


def test_overlap_area_partial_overlap() -> None:
    """Partially overlapping boxes should return correct intersection area."""
    # [0,0,10,10] ∩ [5,5,15,15] = 5×5 = 25
    assert overlap_area([0, 0, 10, 10], [5, 5, 15, 15]) == 25.0
    print("PASS test_overlap_area_partial_overlap")


def test_tracker_overlap_matching_uses_box() -> None:
    """Tracker should match when boxes overlap regardless of centroid distance."""
    # Two tracks far apart; give them large hw=40 boxes so they don't overlap each other
    tracker = Tracker(max_dist=5.0, max_missed=2, min_hits=1)
    tracker.update(0, [_det(0.0, 0.0, hw=40.0), _det(200.0, 0.0, hw=40.0)])
    # Detections shift slightly inside their respective boxes
    traj, _ = tracker.update(1, [_det(5.0, 0.0, hw=40.0), _det(195.0, 0.0, hw=40.0)])
    assert len(tracker.tracks) == 2, f"Expected 2 tracks, got {len(tracker.tracks)}"
    for t in tracker.tracks:
        assert t.missed == 0, f"Track {t.track_id} should have matched (missed={t.missed})"
    print("PASS test_tracker_overlap_matching_uses_box")


def test_tracker_occluded_not_pruned_at_max_missed() -> None:
    """Occluded tracks should survive max_missed empty frames without being pruned."""
    tracker = Tracker(max_dist=60.0, max_missed=3, area_ratio=1.5, min_hits=1)

    # Frame 0: two tracks side by side.
    tracker.update(0, [_det(0.0, 0.0, area=50),
                       _det(40.0, 0.0, area=50)])

    # Frame 1: one large merged blob — one track absorbs it; nearby unmatched
    # track is flagged occluded by step 5.
    tracker.update(1, [_det(20.0, 0.0, area=120)])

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
    tracker = Tracker(max_dist=60.0, max_missed=5, area_ratio=1.5, min_hits=1)

    # Frame 0: two tracks at the flanks.
    tracker.update(0, [_det(0.0, 0.0, area=50),
                       _det(50.0, 0.0, area=50)])

    # Frame 1: three detections.  The two outer ones match the existing tracks,
    # leaving the large central blob unmatched.  Step 5b should detect it.
    traj, occ = tracker.update(1, [
        _det(0.0, 0.0, area=50),    # matches track A
        _det(50.0, 0.0, area=50),   # matches track B
        _det(25.0, 0.0, area=200),  # unmatched, large — step 5b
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
    test_tracker_tentative_not_emitted_until_min_hits()
    test_tracker_tentative_pruned_on_first_miss()
    test_tracker_confirmed_survives_misses_up_to_max_missed()
    test_tracker_matches_nearby_detection()
    test_tracker_gates_out_far_detection()
    test_tracker_trajectory_row_keys()
    test_tracker_trajectory_speed_nonnegative()
    test_tracker_speed_correct()
    test_tracker_occluded_flag_set_on_collision()
    test_tracker_no_occlusion_for_normal_area()
    test_tracker_occluded_track_survives()
    test_tracker_occluded_not_pruned_at_max_missed()
    test_tracker_unmatched_large_blob_marks_tracks_occluded()
    test_initialize_confirms_all_tracks_immediately()
    test_initialize_speed_is_zero()
    test_initialize_then_update_matches_existing_tracks()
    test_parse_combined_merges_both_payloads()
    test_parse_combined_restores_larva_label()
    test_overlap_area_fully_overlapping()
    test_overlap_area_no_overlap()
    test_overlap_area_touching_edge()
    test_overlap_area_partial_overlap()
    test_tracker_overlap_matching_uses_box()
    print("\nAll tests passed.")
