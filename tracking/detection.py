"""
@name: tracking.detection
@description:
    Mask R-CNN detection utilities for L1 larva detection.  Provides model
    loading, prediction post-processing, bounding-box visualisation, and
    COCO-style RLE mask encode/decode helpers.

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from pycocotools import mask as coco_mask


def center_crop_frame(
    img: np.ndarray,
    crop_h: int = 300,
    crop_w: int = 400,
) -> tuple[np.ndarray, int, int]:
    """Crop a grayscale frame to a centered (crop_h × crop_w) region.

    The crop origin is derived from image dimensions:
        y0 = (H - crop_h) // 2
        x0 = (W - crop_w) // 2

    Parameters
    ----------
    img : np.ndarray
        Uint8 grayscale image with shape ``(H, W)``.
    crop_h : int
        Height of the output crop in pixels (default 300).
    crop_w : int
        Width of the output crop in pixels (default 400).

    Returns
    -------
    cropped : np.ndarray
        Cropped image with shape ``(crop_h, crop_w)``.
    x0 : int
        Horizontal offset of the crop origin in full-image coordinates.
    y0 : int
        Vertical offset of the crop origin in full-image coordinates.
    """
    H, W = img.shape
    y0 = (H - crop_h) // 2
    x0 = (W - crop_w) // 2
    return img[y0:y0 + crop_h, x0:x0 + crop_w], x0, y0


def load_maskrcnn(
    model_path: str | Path,
    num_classes: int = 3,
    device: str | None = None,
    rpn_pre_nms_top_n_test: int = 1000,
    rpn_post_nms_top_n_test: int = 1000,
    box_detections_per_img: int = 100,
) -> torch.nn.Module:
    """Load a Mask R-CNN model (ResNet-50 FPN backbone) from a checkpoint file.

    Replaces the default box and mask predictor heads to match *num_classes*,
    loads the saved state dict from *model_path*, and returns the model in
    eval mode on the resolved device.

    Parameters
    ----------
    model_path : str or Path
        Path to the saved ``state_dict`` checkpoint (``.pth``).
    num_classes : int
        Number of output classes including background (default 3:
        background + embryo + larva).
    device : str or None
        Target device (e.g. ``'cuda'``, ``'cpu'``).  When ``None`` (default),
        CUDA is used if available, otherwise CPU.
    rpn_pre_nms_top_n_test : int
        Number of proposals to keep before NMS during inference (default 1000;
        reduce to ~200 when few objects per frame to cut RPN overhead).
    rpn_post_nms_top_n_test : int
        Number of proposals to keep after NMS during inference (default 1000;
        reduce to ~100 for sparse scenes).
    box_detections_per_img : int
        Maximum detections per image (default 100; reduce to ~20 for sparse
        scenes).

    Returns
    -------
    torch.nn.Module
        Mask R-CNN model in eval mode on *device*.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=None,
        rpn_pre_nms_top_n_test=rpn_pre_nms_top_n_test,
        rpn_post_nms_top_n_test=rpn_post_nms_top_n_test,
        box_detections_per_img=box_detections_per_img,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        256,
        num_classes,
    )

    model.load_state_dict(
        torch.load(str(model_path), map_location=torch.device(device))
    )
    model.to(device)
    model.eval()
    return model


def predict_detection_bb(
    pred: dict,
    threshold: float,
    box_dims: tuple[int, int],
    img_dims: tuple[int, int],
    nms_iou_threshold: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Post-process a Mask R-CNN prediction into fixed-size ROI boxes and masks.

    Filters detections by *threshold*, recentres each box to a fixed
    ``(box_dims[0], box_dims[1])`` window around the detection centre,
    clamps boxes to the image boundary, crops the corresponding mask region,
    and applies greedy IoU-based NMS on the fixed-size boxes to suppress
    duplicate detections of the same object.

    Parameters
    ----------
    pred : dict
        Raw model output dict with keys ``'scores'``, ``'boxes'``,
        ``'masks'``, and ``'labels'``.
    threshold : float
        Minimum confidence score for a detection to be kept.
    box_dims : tuple[int, int]
        ``(width, height)`` of the fixed ROI window in pixels.
    img_dims : tuple[int, int]
        ``(H, W)`` of the source image; used to clamp boxes.
    nms_iou_threshold : float
        IoU threshold for suppressing duplicate fixed-size boxes (default
        0.3).  Detections are already score-sorted by Mask R-CNN; a box is
        suppressed if its IoU with any previously kept box exceeds this value.
        Set to 1.0 to disable.

    Returns
    -------
    boxes : np.ndarray, shape (N, 4)
        Fixed-size bounding boxes in ``[x0, y0, x1, y1]`` pixel coordinates.
    masks : np.ndarray, shape (N, roi_y, roi_x)
        Binary masks (uint8) cropped to each ROI, or ``None`` if the model
        produced no mask output.
    labels : np.ndarray, shape (N,)
        Integer class labels (uint8), or ``None`` if not present.
    """
    scores = pred['scores'].cpu().data.numpy()
    keep = scores >= threshold
    # Track original pred indices so we can index pred['masks'] by scalar later,
    # avoiding a full-frame (N, H, W) intermediate array.
    keep_idx = np.where(keep)[0]

    boxes = pred['boxes'][keep].long().cpu().data.numpy()
    labels = (
        pred['labels'][keep].cpu().data.numpy().astype(np.uint8)
        if 'labels' in pred
        else None
    )

    n = boxes.shape[0]
    roi_w, roi_h = int(box_dims[0]), int(box_dims[1])
    img_h, img_w = int(img_dims[0]), int(img_dims[1])

    cx = (boxes[:, 0] + boxes[:, 2]) // 2
    cy = (boxes[:, 1] + boxes[:, 3]) // 2

    B = np.zeros((n, 4), dtype=int)
    B[:, 0] = cx - roi_w // 2
    B[:, 1] = cy - roi_h // 2
    B[:, 2] = B[:, 0] + roi_w
    B[:, 3] = B[:, 1] + roi_h

    # Vectorised boundary clamp
    right_overflow = B[:, 2] >= img_w
    bottom_overflow = B[:, 3] >= img_h
    B[right_overflow, 2] = img_w
    B[right_overflow, 0] = img_w - roi_w
    B[bottom_overflow, 3] = img_h
    B[bottom_overflow, 1] = img_h - roi_h

    # Clamp left/top edges that went negative after centering
    left_underflow = B[:, 0] < 0
    top_underflow = B[:, 1] < 0
    B[left_underflow, 0] = 0
    B[left_underflow, 2] = roi_w
    B[top_underflow, 1] = 0
    B[top_underflow, 3] = roi_h

    # Greedy NMS on fixed-size boxes to remove duplicates for the same object.
    # Mask R-CNN returns detections score-sorted, so earlier boxes are higher
    # confidence and are preferred.
    kept = np.arange(n, dtype=int)
    if n > 1 and nms_iou_threshold < 1.0:
        bt = torch.tensor(B, dtype=torch.float32)
        iou = torchvision.ops.box_iou(bt, bt).numpy()
        kept_list = []
        suppressed = np.zeros(n, dtype=bool)
        for i in range(n):
            if suppressed[i]:
                continue
            kept_list.append(i)
            for j in range(i + 1, n):
                if iou[i, j] > nms_iou_threshold:
                    suppressed[j] = True
        kept = np.array(kept_list, dtype=int)
        B = B[kept]
        if labels is not None:
            labels = labels[kept]
        n = len(kept)

    # Crop masks one ROI at a time directly from the float32 model output.
    # This avoids materialising a full-frame (N, H, W) intermediate bool/uint8
    # array (~160 MB for a 2008×2008 frame with 20 detections).
    M = None
    if 'masks' in pred:
        M = np.zeros((n, roi_h, roi_w), dtype=np.uint8)
        for i in range(n):
            x0, y0, x1, y1 = B[i]
            orig = int(keep_idx[kept[i]])
            M[i] = (pred['masks'][orig, 0, y0:y1, x0:x1].cpu().numpy() > 0.5).astype(np.uint8)

    return B, M, labels


def plot_boxes_on_image(
    boxes: np.ndarray,
    image: np.ndarray,
    ax: Optional[matplotlib.axes.Axes] = None,
    color: list[str] | str = 'r',
    labels: Optional[np.ndarray] = None,
) -> matplotlib.axes.Axes:
    """Draw bounding boxes on a matplotlib axes, optionally coloured by label.

    Parameters
    ----------
    boxes : np.ndarray, shape (N, 4)
        Bounding boxes in ``[x0, y0, x1, y1]`` pixel coordinates.
    image : np.ndarray
        2-D grayscale image to display as background.
    ax : matplotlib.axes.Axes, optional
        Target axes; a new figure is created when ``None``.
    color : list[str] or str
        Single colour string or list indexed by label value.
    labels : np.ndarray, optional
        Integer label per box used to index *color*.  All boxes are drawn in
        ``color[0]`` when ``None``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes used for drawing.
    """
    if ax is None:
        _, ax = plt.subplots(1, 1)
    if not isinstance(color, (list, np.ndarray)):
        color = [color]
    if labels is None:
        labels = np.zeros(len(boxes), dtype=int)

    ax.imshow(image, cmap='gray')
    for i, box in enumerate(boxes):
        c = color[int(labels[i])]
        x0, y0, x1, y1 = box
        w, h = abs(x1 - x0), abs(y1 - y0)
        rect = patches.Rectangle(
            (x0, y0), w, h,
            linewidth=1,
            edgecolor=c,
            facecolor='none',
        )
        ax.text(x0 + w // 2, y0 + h // 2, str(i), color=c)
        ax.add_patch(rect)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def encode_masks(masks: np.ndarray) -> list[dict]:
    """Encode a stack of binary masks to COCO-style RLE dicts for JSON storage.

    Each mask is converted to a Fortran-contiguous uint8 array (required by
    pycocotools) before encoding.  The ``counts`` field is stored as a UTF-8
    string so the result is directly JSON-serialisable.

    Parameters
    ----------
    masks : np.ndarray, shape (N, H, W), dtype uint8
        Binary instance masks; non-zero pixels are treated as foreground.

    Returns
    -------
    list[dict]
        List of N RLE dicts, each with keys ``'size'`` (``[H, W]``) and
        ``'counts'`` (str).
    """
    n, h, w = masks.shape
    # pycocotools expects (H, W, N) Fortran-contiguous uint8
    m_hwn = np.asfortranarray(masks.transpose(1, 2, 0).astype(np.uint8))
    rles: list[dict] = coco_mask.encode(m_hwn)
    for rle in rles:
        rle['counts'] = rle['counts'].decode('utf-8')
    return rles


def tighten_boxes(
    boxes: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    """Replace loose ROI boxes with tight bounding boxes derived from mask extents.

    For each detection, finds the row/column extent of non-zero pixels in the
    corresponding mask and translates those extents from mask-relative coordinates
    to full-image coordinates using the original box origin.  Falls back to the
    original box when the mask is empty.

    Parameters
    ----------
    boxes : np.ndarray, shape (N, 4)
        Original bounding boxes ``[x1, y1, x2, y2]`` in image coordinates.
    masks : np.ndarray, shape (N, H, W), dtype uint8
        Binary segmentation masks cropped to each ROI.  Each mask's spatial
        extent must match the corresponding box dimensions.

    Returns
    -------
    np.ndarray, shape (N, 4), dtype int32
        Tight bounding boxes ``[x1, y1, x2, y2]`` derived from mask extents.
    """
    tight = boxes.copy().astype(np.int32)
    for i in range(len(boxes)):
        mask = masks[i]
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not rows.any():
            continue  # empty mask — keep original box
        rmin, rmax = int(np.where(rows)[0][0]),  int(np.where(rows)[0][-1])
        cmin, cmax = int(np.where(cols)[0][0]),  int(np.where(cols)[0][-1])
        x1, y1 = int(boxes[i, 0]), int(boxes[i, 1])
        tight[i] = [x1 + cmin, y1 + rmin, x1 + cmax + 1, y1 + rmax + 1]
    return tight


def encode_masks_list(masks: list[np.ndarray]) -> list[dict]:
    """Encode a list of variable-size binary masks to COCO-style RLE dicts.

    Unlike :func:`encode_masks`, masks in *masks* may each have a different
    shape.  Each is encoded individually so its ``'size'`` field reflects its
    own ``(H, W)``.

    Parameters
    ----------
    masks : list of np.ndarray, each shape (H_i, W_i), dtype uint8
        Per-instance binary masks; non-zero pixels are foreground.

    Returns
    -------
    list[dict]
        List of RLE dicts, each with keys ``'size'`` and ``'counts'`` (str).
    """
    rles = []
    for m in masks:
        rle = coco_mask.encode(np.asfortranarray(m.astype(np.uint8)))
        rle['counts'] = rle['counts'].decode('utf-8')
        rles.append(rle)
    return rles


def decode_masks_list(rles: list[dict]) -> list[np.ndarray]:
    """Decode a list of COCO-style RLE dicts to variable-size binary masks.

    Each RLE is decoded individually, so the returned masks may differ in shape.

    Parameters
    ----------
    rles : list[dict]
        List of RLE dicts with ``'size'`` and ``'counts'`` (str), as produced
        by :func:`encode_masks_list`.

    Returns
    -------
    list of np.ndarray, each shape (H_i, W_i), dtype uint8
        Decoded binary instance masks.
    """
    masks = []
    for r in rles:
        rle = {'size': r['size'], 'counts': r['counts'].encode('utf-8')}
        masks.append(coco_mask.decode(rle).astype(np.uint8))
    return masks


def decode_masks(rles: list[dict]) -> np.ndarray:
    """Decode a list of COCO-style RLE dicts back to a uint8 mask array.

    Parameters
    ----------
    rles : list[dict]
        List of RLE dicts with ``'size'`` (``[H, W]``) and ``'counts'`` (str),
        as produced by :func:`encode_masks` or :func:`encode_masks_list`.
        When all masks share the same size the batch decode path is used;
        otherwise each is decoded individually and zero-padded to a uniform
        ``(H_max, W_max)`` so the returned array is always ``(N, H, W)``.

    Returns
    -------
    np.ndarray, shape (N, H, W), dtype uint8
        Decoded binary instance masks.
    """
    if not rles:
        return np.empty((0, 0, 0), dtype=np.uint8)
    decoded_rles = [
        {'size': r['size'], 'counts': r['counts'].encode('utf-8')}
        for r in rles
    ]
    sizes = [tuple(r['size']) for r in rles]
    if len(set(sizes)) == 1:
        arr: np.ndarray = coco_mask.decode(decoded_rles)  # (H, W, N)
        return arr.transpose(2, 0, 1).astype(np.uint8)    # (N, H, W)
    # Variable-size masks: decode individually and pad to uniform shape.
    h_max = max(s[0] for s in sizes)
    w_max = max(s[1] for s in sizes)
    out = np.zeros((len(rles), h_max, w_max), dtype=np.uint8)
    for i, rle in enumerate(decoded_rles):
        m = coco_mask.decode(rle).astype(np.uint8)  # (H_i, W_i)
        out[i, : m.shape[0], : m.shape[1]] = m
    return out
