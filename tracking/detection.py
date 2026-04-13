"""
@name: tracking.detection
@description:
    Mask R-CNN detection utilities for L1 larva detection.  Provides model
    loading, prediction post-processing, and bounding-box visualisation.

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


def load_maskrcnn(
    model_path: str | Path,
    num_classes: int = 3,
) -> torch.nn.Module:
    """Load a Mask R-CNN model (ResNet-50 FPN backbone) from a checkpoint file.

    Replaces the default box and mask predictor heads to match *num_classes*,
    loads the saved state dict from *model_path*, and returns the model in
    eval mode on CPU.

    Parameters
    ----------
    model_path : str or Path
        Path to the saved ``state_dict`` checkpoint (``.pth``).
    num_classes : int
        Number of output classes including background (default 3:
        background + embryo + larva).

    Returns
    -------
    torch.nn.Module
        Mask R-CNN model in eval mode.
    """
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        256,
        num_classes,
    )

    model.load_state_dict(
        torch.load(str(model_path), map_location=torch.device('cpu'))
    )
    model.eval()
    return model


def predict_detection_bb(
    pred: dict,
    threshold: float,
    box_dims: tuple[int, int],
    img_dims: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Post-process a Mask R-CNN prediction into fixed-size ROI boxes and masks.

    Filters detections by *threshold*, recentres each box to a fixed
    ``(box_dims[0], box_dims[1])`` window around the detection centre,
    clamps boxes to the image boundary, and crops the corresponding mask
    region.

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
    scores = pred['scores'].data.numpy()
    keep = scores >= threshold

    boxes = pred['boxes'][keep].long().data.numpy()
    masks = (
        (pred['masks'][keep] > 0.5).squeeze(1).data.numpy().astype(np.uint8)
        if 'masks' in pred
        else None
    )
    labels = (
        pred['labels'][keep].data.numpy().astype(np.uint8)
        if 'labels' in pred
        else None
    )

    n = boxes.shape[0]
    roi_w, roi_h = int(box_dims[0]), int(box_dims[1])
    img_h, img_w = int(img_dims[0]), int(img_dims[1])

    B = np.zeros((n, 4), dtype=int)
    B[:, :2] = boxes[:, :2]          # x0, y0 from model prediction
    B[:, 2] = boxes[:, 0] + roi_w    # x1
    B[:, 3] = boxes[:, 1] + roi_h    # y1

    M = np.zeros((n, roi_h, roi_w), dtype=np.uint8) if masks is not None else None

    for i in range(n):
        x0, y0, x1, y1 = B[i]
        # Clamp to image boundaries
        if x1 >= img_w:
            x1 = img_w
            x0 = img_w - roi_w
        if y1 >= img_h:
            y1 = img_h
            y0 = img_h - roi_h
        B[i] = [x0, y0, x1, y1]
        if M is not None:
            M[i] = masks[i, y0:y1, x0:x1]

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
