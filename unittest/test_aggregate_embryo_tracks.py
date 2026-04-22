"""Unit tests for scripts/aggregate_embryo_tracks.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.aggregate_embryo_tracks import (
    TrackInfo,
    _classify_fov,
    _dist,
    _match_embryos_to_tracks,
    _build_worm_records,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_track(
    track_id: int,
    first_frame: int = 10,
    last_frame: int = 100,
    n_frames: int = 91,
    first_cx: float = 200.0,
    first_cy: float = 200.0,
    last_cx: float = 200.0,
    last_cy: float = 200.0,
) -> TrackInfo:
    return TrackInfo(
        track_id=track_id,
        first_frame=first_frame,
        last_frame=last_frame,
        n_frames=n_frames,
        first_cx=first_cx,
        first_cy=first_cy,
        last_cx=last_cx,
        last_cy=last_cy,
    )


def _make_embryo(
    roi_id: int,
    cx: float = 200.0,
    cy: float = 200.0,
    hatching_at_frame: int = 10,
) -> dict:
    return {
        'roi_id': roi_id,
        'cx': cx,
        'cy': cy,
        'created_at_frame': 0,
        'hatching_at_frame': hatching_at_frame,
    }


# ---------------------------------------------------------------------------
# _dist
# ---------------------------------------------------------------------------

class TestDist:
    def test_zero(self) -> None:
        assert _dist(0, 0, 0, 0) == pytest.approx(0.0)

    def test_horizontal(self) -> None:
        assert _dist(0, 0, 3, 0) == pytest.approx(3.0)

    def test_pythagorean(self) -> None:
        assert _dist(0, 0, 3, 4) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# _classify_fov
# ---------------------------------------------------------------------------

class TestClassifyFov:
    def test_no_boundary_contact(self) -> None:
        t = _make_track(1, first_cx=500.0, first_cy=500.0,
                        last_cx=500.0, last_cy=500.0)
        _classify_fov({1: t}, img_h=1000, img_w=1000, fov_boundary=50)
        assert not t.left_fov
        assert not t.fov_return

    def test_left_fov_last_position_near_edge(self) -> None:
        t = _make_track(1, first_cx=500.0, first_cy=500.0,
                        last_cx=10.0, last_cy=500.0)
        _classify_fov({1: t}, img_h=1000, img_w=1000, fov_boundary=50)
        assert t.left_fov
        assert not t.fov_return

    def test_fov_return_first_position_near_edge_nonzero_frame(self) -> None:
        t = _make_track(1, first_frame=200, first_cx=10.0, first_cy=500.0,
                        last_cx=500.0, last_cy=500.0)
        _classify_fov({1: t}, img_h=1000, img_w=1000, fov_boundary=50)
        assert not t.left_fov
        assert t.fov_return

    def test_frame0_track_not_flagged_as_fov_return(self) -> None:
        t = _make_track(1, first_frame=0, first_cx=10.0, first_cy=500.0,
                        last_cx=500.0, last_cy=500.0)
        _classify_fov({1: t}, img_h=1000, img_w=1000, fov_boundary=50)
        assert not t.fov_return

    def test_bottom_edge(self) -> None:
        t = _make_track(1, first_cx=500.0, first_cy=500.0,
                        last_cx=500.0, last_cy=990.0)
        _classify_fov({1: t}, img_h=1000, img_w=1000, fov_boundary=50)
        assert t.left_fov


# ---------------------------------------------------------------------------
# _match_embryos_to_tracks
# ---------------------------------------------------------------------------

class TestMatchEmbryosToTracks:
    def test_single_exact_match(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10)]
        trk = {1: _make_track(1, first_frame=10, first_cx=200.0, first_cy=200.0,
                               n_frames=50)}
        e2t, spurious = _match_embryos_to_tracks(
            emb, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {0: 1}
        assert spurious == set()

    def test_no_match_outside_radius(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10)]
        trk = {1: _make_track(1, first_frame=10, first_cx=500.0, first_cy=500.0,
                               n_frames=50)}
        e2t, spurious = _match_embryos_to_tracks(
            emb, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {}
        assert spurious == set()

    def test_spurious_short_track_near_embryo(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10)]
        trk = {
            1: _make_track(1, first_frame=10, first_cx=205.0, first_cy=200.0,
                           n_frames=3),   # short → spurious
        }
        e2t, spurious = _match_embryos_to_tracks(
            emb, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {}
        assert 1 in spurious

    def test_spurious_excluded_primary_chosen(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10)]
        trk = {
            1: _make_track(1, first_frame=10, first_cx=202.0, first_cy=200.0,
                           n_frames=3),   # spurious
            2: _make_track(2, first_frame=12, first_cx=210.0, first_cy=200.0,
                           n_frames=50),  # primary
        }
        e2t, spurious = _match_embryos_to_tracks(
            emb, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {0: 2}
        assert 1 in spurious

    def test_two_embryos_two_tracks_matched(self) -> None:
        embryos = [
            _make_embryo(0, cx=100.0, cy=100.0, hatching_at_frame=10),
            _make_embryo(1, cx=800.0, cy=800.0, hatching_at_frame=20),
        ]
        trk = {
            1: _make_track(1, first_frame=10, first_cx=105.0, first_cy=100.0,
                           n_frames=50),
            2: _make_track(2, first_frame=20, first_cx=798.0, first_cy=802.0,
                           n_frames=50),
        }
        e2t, spurious = _match_embryos_to_tracks(
            embryos, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {0: 1, 1: 2}
        assert spurious == set()

    def test_unhatched_embryo_not_matched(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=-1)]
        trk = {1: _make_track(1, first_frame=10, first_cx=200.0, first_cy=200.0,
                               n_frames=50)}
        e2t, spurious = _match_embryos_to_tracks(
            emb, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {}
        assert spurious == set()

    def test_outside_hatch_window_not_candidate(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10)]
        trk = {1: _make_track(1, first_frame=200, first_cx=200.0, first_cy=200.0,
                               n_frames=50)}
        e2t, _ = _match_embryos_to_tracks(
            emb, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        assert e2t == {}

    def test_each_track_assigned_at_most_once(self) -> None:
        """Two embryos near the same track: only the nearer one gets it."""
        embryos = [
            _make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10),
            _make_embryo(1, cx=210.0, cy=200.0, hatching_at_frame=10),
        ]
        trk = {1: _make_track(1, first_frame=10, first_cx=202.0, first_cy=200.0,
                               n_frames=50)}
        e2t, _ = _match_embryos_to_tracks(
            embryos, trk, match_radius=80, hatch_window=50, min_track_frames=10
        )
        # Track 1 should be assigned to embryo 0 (nearer), not both.
        assert len(e2t) == 1
        assert e2t.get(0) == 1


# ---------------------------------------------------------------------------
# _build_worm_records
# ---------------------------------------------------------------------------

class TestBuildWormRecords:
    def test_matched_embryo_gets_worm_id(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=10)]
        trk = {1: _make_track(1, first_frame=10, first_cx=200.0, first_cy=200.0)}
        e2t = {0: 1}
        records, t2w = _build_worm_records(emb, trk, e2t, set())
        assert len(records) == 1
        r = records[0]
        assert r.worm_id == 1
        assert r.embryo_id == 0
        assert r.primary_track_id == 1
        assert t2w[1] == 1

    def test_unmatched_embryo_gets_worm_id_no_track(self) -> None:
        emb = [_make_embryo(0, cx=200.0, cy=200.0, hatching_at_frame=-1)]
        records, t2w = _build_worm_records(emb, {}, {}, set())
        assert len(records) == 1
        assert records[0].primary_track_id == -1
        assert t2w == {}

    def test_spurious_tracks_excluded(self) -> None:
        emb = [_make_embryo(0, hatching_at_frame=10)]
        trk = {
            1: _make_track(1, first_frame=10, n_frames=3),  # spurious
            2: _make_track(2, first_frame=10, n_frames=50), # primary
        }
        e2t = {0: 2}
        records, t2w = _build_worm_records(emb, trk, e2t, {1})
        assert 1 not in t2w
        assert 2 in t2w

    def test_pre_existing_track_flagged(self) -> None:
        trk = {1: _make_track(1, first_frame=0, last_frame=100)}
        records, t2w = _build_worm_records([], trk, {}, set())
        assert records[0].pre_existing is True

    def test_worm_ids_are_sequential_from_one(self) -> None:
        embryos = [
            _make_embryo(0, cx=100.0, cy=100.0, hatching_at_frame=10),
            _make_embryo(1, cx=800.0, cy=800.0, hatching_at_frame=20),
        ]
        trk = {
            1: _make_track(1, first_frame=10, first_cx=100.0, first_cy=100.0),
            2: _make_track(2, first_frame=20, first_cx=800.0, first_cy=800.0),
        }
        e2t = {0: 1, 1: 2}
        records, _ = _build_worm_records(embryos, trk, e2t, set())
        ids = [r.worm_id for r in records]
        assert ids == list(range(1, len(records) + 1))

    def test_fov_flags_propagated(self) -> None:
        trk = {
            1: _make_track(1, first_frame=50, last_cx=10.0, last_cy=500.0),
        }
        trk[1].left_fov = True
        records, _ = _build_worm_records([], trk, {}, set())
        assert records[0].left_fov is True
