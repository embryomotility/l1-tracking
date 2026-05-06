"""Unit tests for fill operations in viewer/assign_worm_tracks.py."""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from viewer.assign_worm_tracks import (
    WormAssignState,
    _fill_forward,
    _fill_backward,
)


def _make_state(worm_tracks: np.ndarray, worm_idx: int = 0) -> WormAssignState:
    """Build a minimal WormAssignState for testing."""
    W, T, _ = worm_tracks.shape
    worms = [{'worm_id': i + 1, 'embryo_id': -1, 'embryo_cx': -1.0,
               'embryo_cy': -1.0, 'hatch_frame': -1, 'primary_track_id': -1,
               'first_larval_frame': -1, 'last_larval_frame': -1}
             for i in range(W)]
    return WormAssignState(worm_tracks=worm_tracks, worm_idx=worm_idx, worms=worms)


def _make_by_frame(track_id: int, frames: list[int]) -> dict:
    """Build a by_frame dict with a single track."""
    bf = {}
    for f in frames:
        cx, cy = float(track_id * 10 + f), 0.0
        bf[f] = [(track_id, cx, cy, False)]
    return bf


class TestFillForward:
    def test_basic(self):
        """Fill forward from frame 2 through frames 3-5 where track 1 exists."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 2] = [1, 12.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(1, list(range(0, 8)))

        n = _fill_forward(state, 2, by_frame)
        assert n == 5   # frames 3-7
        assert all(wt[0, f, 0] == 1 for f in range(3, 8))

    def test_stops_at_gap(self):
        """Fill forward stops when track is absent from by_frame."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 2] = [1, 12.0, 0.0]
        state = _make_state(wt)
        # Track 1 present at frames 0-4 only (gap at 5)
        by_frame = _make_by_frame(1, [0, 1, 2, 3, 4])

        n = _fill_forward(state, 2, by_frame)
        assert n == 2   # frames 3-4
        assert wt[0, 5, 0] < 0

    def test_stops_at_already_assigned(self):
        """Fill forward does not overwrite existing assignments."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 2] = [1, 12.0, 0.0]
        wt[0, 5] = [99, 0.0, 0.0]   # pre-existing assignment
        state = _make_state(wt)
        by_frame = _make_by_frame(1, list(range(0, 10)))

        n = _fill_forward(state, 2, by_frame)
        assert n == 2   # frames 3-4 only (stops before 5)
        assert wt[0, 5, 0] == 99.0   # preserved

    def test_no_fill_when_unassigned(self):
        """Fill forward returns 0 when current frame has no assignment."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        state = _make_state(wt)
        by_frame = _make_by_frame(1, list(range(0, 10)))
        n = _fill_forward(state, 2, by_frame)
        assert n == 0

    def test_pushes_undo_batch(self):
        """Fill forward pushes a batch undo entry."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 2] = [1, 12.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(1, list(range(0, 6)))

        assert len(state.undo_stack) == 0
        _fill_forward(state, 2, by_frame)
        assert len(state.undo_stack) == 1
        assert isinstance(state.undo_stack[0], list)


class TestFillBackward:
    def test_basic(self):
        """Fill backward from frame 7 through frames 5-6 where track 2 exists."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 7] = [2, 27.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(2, list(range(3, 10)))

        n = _fill_backward(state, 7, by_frame)
        assert n == 4   # frames 6-3
        assert all(wt[0, f, 0] == 2 for f in range(3, 7))

    def test_stops_at_gap(self):
        """Fill backward stops when track absent."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 7] = [2, 27.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(2, [5, 6, 7, 8, 9])   # no 0-4

        n = _fill_backward(state, 7, by_frame)
        assert n == 2   # frames 6-5
        assert wt[0, 4, 0] < 0

    def test_stops_at_already_assigned(self):
        """Fill backward does not overwrite existing assignment."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 7] = [2, 27.0, 0.0]
        wt[0, 5] = [99, 0.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(2, list(range(0, 10)))

        n = _fill_backward(state, 7, by_frame)
        assert n == 1   # only frame 6
        assert wt[0, 5, 0] == 99.0


class TestFullFill:
    def test_fills_both_directions(self):
        """Calling fill_forward + fill_backward from anchor fills both directions."""
        wt = np.full((1, 20, 3), -1.0, dtype=np.float32)
        wt[0, 10] = [5, 105.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(5, list(range(5, 16)))

        nf = _fill_forward(state, 10, by_frame)
        nb = _fill_backward(state, 10, by_frame)

        assert nf == 5   # frames 11-15
        assert nb == 5   # frames 9-5
        assert all(wt[0, f, 0] == 5 for f in range(5, 16))


class TestUndoBehavior:
    def test_undo_single_click(self):
        """Single-frame undo restores previous value."""
        wt = np.full((1, 10, 3), -1.0, dtype=np.float32)
        wt[0, 3] = [7, 73.0, 0.0]
        state = _make_state(wt)
        by_frame = _make_by_frame(7, [3, 4, 5])

        _fill_forward(state, 3, by_frame)
        assert wt[0, 4, 0] == 7.0

        # Simulate undo
        entry = state.undo_stack.pop()
        for wi, f, old_val in entry:
            wt[wi, f] = old_val

        assert wt[0, 4, 0] < 0   # restored
        assert wt[0, 5, 0] < 0   # also restored (was in same batch)
