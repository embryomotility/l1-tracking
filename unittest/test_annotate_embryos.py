"""Unit tests for rois_fixed export logic in viewer/annotate_embryos.py."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from viewer.annotate_embryos import (
    EmbryoROI,
    _save_all_frames,
    fixed_roi_boxes,
    fixed_roi_list,
    roi_labels,
    active_rois,
)


def _roi(x: int, size: int = 40, **kw: object) -> EmbryoROI:
    """Build a square ROI at ``(x, 100)`` starting at frame 0 by default."""
    kw.setdefault("created_at_frame", 0)
    return EmbryoROI(x, 100, x + size, 100 + size, **kw)


class TestFixedRois:
    """Behaviour of :func:`fixed_roi_list` and :func:`fixed_roi_boxes`."""

    def test_excludes_rois_deleted_at_frame_zero_and_keeps_order(self) -> None:
        a, gone, b = _roi(10), _roi(100, deleted_at_frame=0), _roi(200)
        assert fixed_roi_list([a, gone, b]) == [a, b]

    def test_boxes_shape_dtype_and_values(self) -> None:
        boxes = fixed_roi_boxes([_roi(10), _roi(200)], 2000, 2000)
        assert boxes.shape == (2, 4) and boxes.dtype == np.int32
        assert boxes.tolist() == [[10, 100, 50, 140], [200, 100, 240, 140]]

    def test_empty(self) -> None:
        assert fixed_roi_boxes([], 100, 100).shape == (0, 4)


class TestSaveWritesFixedRois:
    """``_save_all_frames`` must update rois_fixed.npy and hatch ids."""

    def test_save_updates_rois_fixed_backup_and_hatch_ids(self, tmp_path: Path) -> None:
        emb = tmp_path / "processing" / "embryo"
        emb.mkdir(parents=True)
        orig = np.array([[1, 2, 3, 4]], dtype=np.int32)
        np.save(str(emb / "rois_fixed.npy"), orig)

        gone = _roi(100, deleted_at_frame=0)
        keep = _roi(200, hatching_at_frame=3)
        _save_all_frames([gone, keep], str(tmp_path), 2000, 2000, max_frame=1)

        fixed = np.load(str(emb / "rois_fixed.npy"))
        assert fixed.tolist() == [[200, 100, 240, 140]]
        assert np.load(str(emb / "rois_detected.npy")).tolist() == orig.tolist()

        hatch = json.loads((emb / "hatch_frames.json").read_text())
        assert [h["roi_id"] for h in hatch] == [0]
        assert hatch[0]["hatching_at_frame"] == 3

        # A second save must not overwrite the original backup.
        _save_all_frames([keep], str(tmp_path), 2000, 2000, max_frame=1)
        assert np.load(str(emb / "rois_detected.npy")).tolist() == orig.tolist()


class TestRoiLabels:
    """Numbers shown on boxes stay stable except for frame-0 deletes."""

    @staticmethod
    def _set() -> list[EmbryoROI]:
        """Four ROIs with numpy masks (``==`` between them would raise)."""
        return [_roi(10 + 100 * i, mask=np.ones((40, 40), np.uint8)) for i in range(4)]

    def test_numbers_follow_annotation_order(self) -> None:
        anns = self._set()
        assert roi_labels(anns, active_rois(anns, 0)) == [0, 1, 2, 3]

    def test_delete_at_frame_zero_renumbers_later_embryos(self) -> None:
        anns = self._set()
        anns[1].deleted_at_frame = 0
        assert roi_labels(anns, active_rois(anns, 0)) == [0, 1, 2]
        assert roi_labels(anns, active_rois(anns, 20)) == [0, 1, 2]

    def test_delete_at_later_frame_keeps_numbers(self) -> None:
        anns = self._set()
        anns[1].deleted_at_frame = 5
        assert roi_labels(anns, active_rois(anns, 0)) == [0, 1, 2, 3]
        # After the delete, the survivors keep their original numbers.
        assert roi_labels(anns, active_rois(anns, 10)) == [0, 2, 3]
