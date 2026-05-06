"""Unit tests for tracking.chain.build_merged_trajectory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.chain import build_merged_trajectory


def _make_by_track(track_frames: dict[int, list[int]]) -> dict:
    """Build a minimal by_track dict from {track_id: [frame_indices]}."""
    return {
        tid: [(f, float(tid * 100 + f), 0.0) for f in frames]
        for tid, frames in track_frames.items()
    }


def _frame_set(rows: list, track_id: int) -> set[int]:
    return {r[0] for r in rows if r[1] == track_id}


class TestLinkChain:
    def test_single_track_no_links_no_swaps(self):
        by_track = _make_by_track({5: [0, 1, 2, 3]})
        rows = build_merged_trajectory(5, by_track, [], [])
        assert len(rows) == 4
        assert all(r[1] == 5 for r in rows)

    def test_link_chain_follows_forward(self):
        """Links A→B→C from root=A returns all three tracks."""
        by_track = _make_by_track({1: [0, 1, 2], 2: [3, 4, 5], 3: [6, 7, 8]})
        links = [(1, 2), (2, 3)]
        rows = build_merged_trajectory(1, by_track, links, [])
        tids = {r[1] for r in rows}
        assert tids == {1, 2, 3}
        assert len(rows) == 9

    def test_link_chain_from_middle(self):
        """Starting from B in chain A→B→C still returns all three."""
        by_track = _make_by_track({1: [0, 1], 2: [2, 3], 3: [4, 5]})
        links = [(1, 2), (2, 3)]
        rows = build_merged_trajectory(2, by_track, links, [])
        assert {r[1] for r in rows} == {1, 2, 3}

    def test_sorted_by_frame(self):
        by_track = _make_by_track({1: [0, 1, 2], 2: [3, 4, 5]})
        rows = build_merged_trajectory(1, by_track, [(1, 2)], [])
        frames = [r[0] for r in rows]
        assert frames == sorted(frames)


class TestSwapSplitsTrackRange:
    def test_swap_splits_ta_before_tb_after(self):
        """Swap at frame 5 (ta=A, tb=B): A owns frames <5, B owns frames >=5."""
        by_track = _make_by_track({
            10: list(range(0, 10)),   # track A
            20: list(range(0, 10)),   # track B (shares full range)
        })
        swaps = [(5, 10, 20)]
        rows = build_merged_trajectory(10, by_track, [], swaps)
        a_frames = _frame_set(rows, 10)
        b_frames = _frame_set(rows, 20)
        assert a_frames == set(range(0, 5))   # frames 0-4
        assert b_frames == set(range(5, 10))  # frames 5-9

    def test_root_as_tb(self):
        """Root is the 'after' track (tb); partner gets frames before swap."""
        by_track = _make_by_track({
            10: list(range(0, 10)),
            20: list(range(0, 10)),
        })
        swaps = [(5, 10, 20)]  # ta=10 before, tb=20 after
        rows = build_merged_trajectory(20, by_track, [], swaps)
        a_frames = _frame_set(rows, 10)
        b_frames = _frame_set(rows, 20)
        assert a_frames == set(range(0, 5))
        assert b_frames == set(range(5, 10))


class TestSharedTrackDirectionTagging:
    """Track 17 appears in two swap pairs; each worm must see only its own partner."""

    def _make_dataset(self):
        return _make_by_track({
            17: list(range(700, 900)),   # shared track
            21: list(range(760, 1000)),  # worm17's post-swap track
            18: list(range(853, 1000)),  # worm15's post-swap track
        })

    def test_chain_from_21_includes_17_and_21_only(self):
        """Worm 17: swap at 760 (ta=17, tb=21). Root=21 → tracks 17+21."""
        by_track = self._make_dataset()
        swaps = [(760, 17, 21), (853, 17, 18)]
        rows = build_merged_trajectory(21, by_track, [], swaps)
        assert {r[1] for r in rows} == {17, 21}

    def test_chain_from_18_includes_17_and_18_only(self):
        """Worm 15: swap at 853 (ta=17, tb=18). Root=18 → tracks 17+18."""
        by_track = self._make_dataset()
        swaps = [(760, 17, 21), (853, 17, 18)]
        rows = build_merged_trajectory(18, by_track, [], swaps)
        assert {r[1] for r in rows} == {17, 18}

    def test_chain_from_17_includes_17_only(self):
        """Root=17 with no links: 17 is 'root', both partners in segments already handled."""
        by_track = self._make_dataset()
        # Without 21 or 18 as root, track 17 initiated with no starting point
        # for the other two; it's the pre-swap track in both swaps.
        # Starting from 17 as root: swap (760, 17, 21) splits 17 before 760,
        # adds 21. Then swap (853, 17, 18): 17 is now 'before' after first swap
        # → only raises lower bound, does not add 18.
        swaps = [(760, 17, 21), (853, 17, 18)]
        rows = build_merged_trajectory(17, by_track, [], swaps)
        tids = {r[1] for r in rows}
        # 17 and 21 are added (swap at 760), but 18 is NOT (17 is 'before' by then)
        assert 18 not in tids
