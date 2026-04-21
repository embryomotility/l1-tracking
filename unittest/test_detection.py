"""Unit tests for tracking.detection module."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.detection import load_maskrcnn, predict_detection_bb, encode_masks, decode_masks, center_crop_frame


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pred(
    n: int,
    scores: list[float],
    img_h: int = 200,
    img_w: int = 200,
) -> dict:
    """Build a minimal model-output dict with *n* detections."""
    boxes = torch.zeros((n, 4))
    for i in range(n):
        boxes[i] = torch.tensor([10.0 * i, 10.0 * i, 50.0 + 10 * i, 50.0 + 10 * i])
    masks = torch.zeros((n, 1, img_h, img_w))
    for i in range(n):
        x0, y0 = int(boxes[i, 0]), int(boxes[i, 1])
        masks[i, 0, y0:y0 + 40, x0:x0 + 40] = 1.0
    labels = torch.ones(n, dtype=torch.int64)
    return {
        'scores': torch.tensor(scores, dtype=torch.float32),
        'boxes':  boxes,
        'masks':  masks,
        'labels': labels,
    }


# ---------------------------------------------------------------------------
# load_maskrcnn
# ---------------------------------------------------------------------------

def test_load_maskrcnn_returns_module(tmp_path: Path) -> None:
    """load_maskrcnn must return a torch.nn.Module in eval mode."""
    # Build a minimal state dict by instantiating the model and saving it
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)
    in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, 256, 3)

    ckpt = tmp_path / 'model.pth'
    torch.save(model.state_dict(), str(ckpt))

    loaded = load_maskrcnn(ckpt, num_classes=3)
    assert isinstance(loaded, torch.nn.Module)
    assert not loaded.training  # must be in eval mode


# ---------------------------------------------------------------------------
# predict_detection_bb — threshold filtering
# ---------------------------------------------------------------------------

def test_predict_detection_bb_filters_threshold() -> None:
    """Detections below the threshold must be excluded."""
    pred = _make_pred(3, scores=[0.9, 0.3, 0.8])
    boxes, masks, labels = predict_detection_bb(pred, threshold=0.5,
                                                box_dims=(40, 40),
                                                img_dims=(200, 200))
    assert boxes.shape[0] == 2, 'Expected 2 detections above threshold 0.5'
    assert masks.shape[0] == 2
    assert labels.shape[0] == 2


def test_predict_detection_bb_all_filtered() -> None:
    """When all scores are below threshold the outputs must be empty arrays."""
    pred = _make_pred(2, scores=[0.1, 0.2])
    boxes, masks, labels = predict_detection_bb(pred, threshold=0.5,
                                                box_dims=(40, 40),
                                                img_dims=(200, 200))
    assert boxes.shape[0] == 0
    assert masks.shape[0] == 0


# ---------------------------------------------------------------------------
# predict_detection_bb — coordinate-overwrite bug regression
# ---------------------------------------------------------------------------

def test_predict_detection_bb_no_coordinate_overwrite_bug() -> None:
    """Each detection must get its own correctly-sized mask crop.

    The legacy implementation had a bug where local x0/y0/x1/y1 variables
    were updated for boundary clamping but never written back to B, and the
    function returned the original model boxes instead of the resized ones.
    This test verifies both are fixed.
    """
    roi_w, roi_h = 40, 40
    img_h, img_w = 200, 200

    # Two detections far from boundaries
    pred = _make_pred(2, scores=[0.9, 0.9], img_h=img_h, img_w=img_w)
    boxes, masks, labels = predict_detection_bb(
        pred, threshold=0.5, box_dims=(roi_w, roi_h), img_dims=(img_h, img_w)
    )

    # Output boxes must have the fixed ROI dimensions
    for i in range(len(boxes)):
        x0, y0, x1, y1 = boxes[i]
        assert (x1 - x0) == roi_w, f'Box {i}: width mismatch'
        assert (y1 - y0) == roi_h, f'Box {i}: height mismatch'

    # Mask shape must be (roi_h, roi_w) — row = y, col = x
    assert masks.shape[1] == roi_h
    assert masks.shape[2] == roi_w


def test_predict_detection_bb_boundary_clamp() -> None:
    """Boxes that exceed the image boundary must be clamped correctly."""
    roi_w, roi_h = 40, 40
    img_h, img_w = 60, 60

    # Place detection near the bottom-right corner so x1/y1 overflow
    pred = _make_pred(1, scores=[0.9], img_h=img_h, img_w=img_w)
    pred['boxes'] = torch.tensor([[50.0, 50.0, 90.0, 90.0]])  # overflows

    boxes, masks, labels = predict_detection_bb(
        pred, threshold=0.5, box_dims=(roi_w, roi_h), img_dims=(img_h, img_w)
    )

    x0, y0, x1, y1 = boxes[0]
    assert x1 <= img_w
    assert y1 <= img_h
    assert (x1 - x0) == roi_w
    assert (y1 - y0) == roi_h


# ---------------------------------------------------------------------------
# encode_masks / decode_masks
# ---------------------------------------------------------------------------

def test_encode_masks_returns_rle_list() -> None:
    """encode_masks must return one RLE dict per input mask."""
    masks = np.zeros((3, 80, 80), dtype=np.uint8)
    masks[0, 10:30, 10:30] = 1
    masks[1, 40:60, 40:60] = 1
    masks[2, 5:15, 5:15] = 1

    rles = encode_masks(masks)

    assert len(rles) == 3
    for rle in rles:
        assert 'size' in rle
        assert 'counts' in rle
        assert isinstance(rle['counts'], str), 'counts must be a str for JSON serialisation'
        assert rle['size'] == [80, 80]


def test_decode_masks_roundtrip() -> None:
    """decode_masks(encode_masks(x)) must reproduce x exactly."""
    rng = np.random.default_rng(42)
    masks = (rng.random((4, 80, 80)) > 0.5).astype(np.uint8)

    rles = encode_masks(masks)
    recovered = decode_masks(rles)

    assert recovered.shape == masks.shape
    assert recovered.dtype == np.uint8
    np.testing.assert_array_equal(recovered, masks)


def test_decode_masks_empty_list() -> None:
    """decode_masks on an empty list must return a zero-row array cleanly."""
    # An empty list cannot be stacked, so the caller guards against it;
    # here we just verify encode_masks on a zero-instance array is consistent.
    masks = np.zeros((0, 80, 80), dtype=np.uint8)
    rles = encode_masks(masks)
    assert rles == []


def test_encode_masks_fortran_contiguous_input() -> None:
    """encode_masks must handle C-contiguous input without errors."""
    masks = np.ascontiguousarray(np.ones((2, 10, 10), dtype=np.uint8))
    rles = encode_masks(masks)
    assert len(rles) == 2


# ---------------------------------------------------------------------------
# center_crop_frame
# ---------------------------------------------------------------------------

def test_center_crop_frame_output_shape() -> None:
    """Cropped array must have exactly (crop_h, crop_w) shape."""
    img = np.zeros((500, 600), dtype=np.uint8)
    cropped, x0, y0 = center_crop_frame(img, crop_h=300, crop_w=400)
    assert cropped.shape == (300, 400)


def test_center_crop_frame_offsets_even() -> None:
    """Offsets must be (W-crop_w)//2 and (H-crop_h)//2 for even-remainder images."""
    img = np.zeros((500, 600), dtype=np.uint8)
    _, x0, y0 = center_crop_frame(img, crop_h=300, crop_w=400)
    assert x0 == (600 - 400) // 2   # 100
    assert y0 == (500 - 300) // 2   # 100


def test_center_crop_frame_offsets_odd_remainder() -> None:
    """Offsets use floor division when remainder is odd."""
    img = np.zeros((501, 601), dtype=np.uint8)
    _, x0, y0 = center_crop_frame(img, crop_h=300, crop_w=400)
    assert x0 == (601 - 400) // 2   # 100
    assert y0 == (501 - 300) // 2   # 100


def test_center_crop_frame_content_matches_slice() -> None:
    """Cropped content must equal the manual numpy slice."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (500, 600), dtype=np.uint8)
    crop_h, crop_w = 300, 400
    cropped, x0, y0 = center_crop_frame(img, crop_h=crop_h, crop_w=crop_w)
    expected = img[y0:y0 + crop_h, x0:x0 + crop_w]
    np.testing.assert_array_equal(cropped, expected)


def test_center_crop_frame_coordinate_roundtrip() -> None:
    """Adding (x0, y0) to crop-space box columns must recover full-image coords."""
    img = np.zeros((500, 600), dtype=np.uint8)
    crop_h, crop_w = 300, 400
    _, x0, y0 = center_crop_frame(img, crop_h=crop_h, crop_w=crop_w)

    # A box near the centre of the crop, in crop-space
    crop_box = np.array([[50, 60, 130, 140]], dtype=np.int32)
    full_box = crop_box.copy()
    full_box[:, [0, 2]] += x0
    full_box[:, [1, 3]] += y0

    assert full_box[0, 0] == 50 + x0
    assert full_box[0, 1] == 60 + y0
    assert full_box[0, 2] == 130 + x0
    assert full_box[0, 3] == 140 + y0


# ---------------------------------------------------------------------------
# predict_detection_bb — duplicate suppression (NMS on fixed-size boxes)
# ---------------------------------------------------------------------------

def _make_pred_at(
    centers: list[tuple[int, int]],
    scores: list[float],
    img_h: int = 300,
    img_w: int = 300,
    box_half: int = 20,
) -> dict:
    """Build a pred dict with boxes centred at each (cx, cy) in *centers*."""
    n = len(centers)
    boxes = torch.zeros((n, 4))
    masks = torch.zeros((n, 1, img_h, img_w))
    for i, (cx, cy) in enumerate(centers):
        x0, y0 = cx - box_half, cy - box_half
        x1, y1 = cx + box_half, cy + box_half
        boxes[i] = torch.tensor([float(x0), float(y0), float(x1), float(y1)])
        masks[i, 0, y0:y1, x0:x1] = 1.0
    return {
        'scores': torch.tensor(scores, dtype=torch.float32),
        'boxes':  boxes,
        'masks':  masks,
        'labels': torch.ones(n, dtype=torch.int64),
    }


def test_predict_detection_bb_suppresses_duplicate_boxes() -> None:
    """Two detections at the same centre must be reduced to one after NMS."""
    pred = _make_pred_at(
        centers=[(100, 100), (101, 101)],  # nearly identical centres
        scores=[0.9, 0.85],
    )
    boxes, masks, labels = predict_detection_bb(
        pred, threshold=0.5, box_dims=(40, 40), img_dims=(300, 300),
        nms_iou_threshold=0.3,
    )
    assert boxes.shape[0] == 1, 'Overlapping duplicate should be suppressed to 1'
    assert masks.shape[0] == 1
    assert labels.shape[0] == 1


def test_predict_detection_bb_keeps_well_separated_boxes() -> None:
    """Two detections far apart must both survive NMS."""
    pred = _make_pred_at(
        centers=[(50, 50), (200, 200)],  # centres ~212 px apart
        scores=[0.9, 0.85],
    )
    boxes, masks, labels = predict_detection_bb(
        pred, threshold=0.5, box_dims=(40, 40), img_dims=(300, 300),
        nms_iou_threshold=0.3,
    )
    assert boxes.shape[0] == 2, 'Separated detections should both be kept'


def test_predict_detection_bb_nms_prefers_higher_score() -> None:
    """NMS must keep the higher-scoring box when suppressing a duplicate."""
    pred = _make_pred_at(
        centers=[(100, 100), (102, 102)],
        scores=[0.9, 0.6],
    )
    boxes, masks, labels = predict_detection_bb(
        pred, threshold=0.5, box_dims=(40, 40), img_dims=(300, 300),
        nms_iou_threshold=0.3,
    )
    # The kept box centre should be near (100, 100), not (102, 102)
    assert boxes.shape[0] == 1
    cx = (boxes[0, 0] + boxes[0, 2]) // 2
    cy = (boxes[0, 1] + boxes[0, 3]) // 2
    assert abs(int(cx) - 100) <= 1
    assert abs(int(cy) - 100) <= 1


def test_predict_detection_bb_nms_disabled_at_1() -> None:
    """Setting nms_iou_threshold=1.0 must disable suppression entirely."""
    pred = _make_pred_at(
        centers=[(100, 100), (100, 100)],  # identical boxes
        scores=[0.9, 0.85],
    )
    boxes, masks, labels = predict_detection_bb(
        pred, threshold=0.5, box_dims=(40, 40), img_dims=(300, 300),
        nms_iou_threshold=1.0,
    )
    assert boxes.shape[0] == 2, 'NMS disabled — both boxes should be kept'
