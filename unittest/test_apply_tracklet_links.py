"""Unit tests for apply_tracklet_links helpers."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.apply_tracklet_links import _apply_swaps_to_rows, _resolve_links, _UnionFind


# ---------------------------------------------------------------------------
# _UnionFind
# ---------------------------------------------------------------------------

class TestUnionFind:
    def test_find_self(self) -> None:
        uf = _UnionFind()
        assert uf.find(5) == 5

    def test_union_keeps_first_as_root(self) -> None:
        uf = _UnionFind()
        uf.union(1, 2)
        assert uf.find(2) == 1
        assert uf.find(1) == 1

    def test_transitive_chain(self) -> None:
        uf = _UnionFind()
        uf.union(1, 2)
        uf.union(2, 3)
        assert uf.find(3) == 1
        assert uf.find(2) == 1


# ---------------------------------------------------------------------------
# _resolve_links
# ---------------------------------------------------------------------------

class TestResolveLinks:
    def test_single_link(self) -> None:
        mapping = _resolve_links([(1, 2)])
        assert mapping == {2: 1}

    def test_chain(self) -> None:
        mapping = _resolve_links([(1, 2), (2, 3)])
        assert mapping[2] == 1
        assert mapping[3] == 1

    def test_no_links(self) -> None:
        assert _resolve_links([]) == {}


# ---------------------------------------------------------------------------
# _apply_swaps_to_rows
# ---------------------------------------------------------------------------

def _make_rows(
    entries: list[tuple[int, int]],
) -> list[dict]:
    """Build minimal trajectory rows from (frame_idx, track_id) pairs."""
    return [{'frame_idx': str(f), 'track_id': str(t)} for f, t in entries]


class TestApplySwapsToRows:
    def test_no_swaps_noop(self) -> None:
        rows = _make_rows([(0, 1), (1, 1), (2, 2)])
        _apply_swaps_to_rows(rows, [])
        assert [r['track_id'] for r in rows] == ['1', '1', '2']

    def test_single_swap_boundary(self) -> None:
        """Rows at frame < F unchanged; rows at frame >= F exchanged."""
        rows = _make_rows([(0, 1), (0, 2), (5, 1), (5, 2), (10, 1), (10, 2)])
        _apply_swaps_to_rows(rows, [(5, 1, 2)])
        ids = {(int(r['frame_idx']), int(r['track_id'])) for r in rows}
        assert (0, 1) in ids    # before swap: unchanged
        assert (0, 2) in ids
        assert (5, 2) in ids    # at swap frame: 1 → 2
        assert (5, 1) in ids    # at swap frame: 2 → 1
        assert (10, 2) in ids   # after swap: 1 → 2
        assert (10, 1) in ids   # after swap: 2 → 1

    def test_unrelated_tracks_unaffected(self) -> None:
        rows = _make_rows([(10, 3), (10, 4)])
        _apply_swaps_to_rows(rows, [(5, 1, 2)])
        assert rows[0]['track_id'] == '3'
        assert rows[1]['track_id'] == '4'

    def test_multiple_swaps_compose(self) -> None:
        """Swap (1,2) at frame 10 then (1,3) at frame 20.

        Original track 2 at frame 25 should end up as track 3:
          - swap@10: 2 → 1
          - swap@20: 1 → 3
        """
        rows = _make_rows([(25, 1), (25, 2), (25, 3)])
        _apply_swaps_to_rows(rows, [(10, 1, 2), (20, 1, 3)])
        id_map = {int(r['frame_idx']): int(r['track_id']) for r in rows}
        # original 1 → swap@10 → 2, swap@20: 2 not involved → stays 2
        # original 2 → swap@10 → 1, swap@20 → 3
        # original 3 → swap@20 → 1
        result = sorted(int(r['track_id']) for r in rows)
        assert result == [1, 2, 3]

    def test_before_swap_frame_unchanged(self) -> None:
        rows = _make_rows([(3, 1), (3, 2)])
        _apply_swaps_to_rows(rows, [(5, 1, 2)])
        assert rows[0]['track_id'] == '1'
        assert rows[1]['track_id'] == '2'

    def test_swap_applied_at_exact_frame(self) -> None:
        rows = _make_rows([(5, 1)])
        _apply_swaps_to_rows(rows, [(5, 1, 2)])
        assert rows[0]['track_id'] == '2'

    def test_unsorted_swaps_sorted_internally(self) -> None:
        """Swaps provided out of order are sorted before application."""
        rows = _make_rows([(15, 1), (15, 2)])
        # swap (1,2) at frame 10, then swap (1,2) again at frame 5 — net effect
        # at frame 15: two swaps cancel out (both ≤ 15), identity restored
        _apply_swaps_to_rows(rows, [(10, 1, 2), (5, 1, 2)])
        # frame 5 swap: 1→2, 2→1; frame 10 swap: 1→2, 2→1; net: restored
        assert rows[0]['track_id'] == '1'
        assert rows[1]['track_id'] == '2'
