"""                            
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 2019-12-05              
"""
import sys
import os
import json
from configparser import ConfigParser,ExtendedInterpolation
import argparse
from inspect import getmembers,isfunction
from typing import Optional
import numpy as np
import time
from tqdm import tqdm
from natsort import natsorted
import glob

import matplotlib.pyplot as plt
import matplotlib.patches as patches

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
#from torchvision import transforms as T
from torchvision.transforms import v2 as T
import torchvision
from embryo_detection._training.engine import train_one_epoch,evaluate
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from embryo_detection import cfg_parse
from embryo_detection.dataloader.data_ptrs import DPtrPath
from tracking.detection import decode_masks_list, center_crop_frame

## Modify as needed
from embryo_detection.pretrained import mask_faster_rcnn as pretrained_model

class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, x_ptr: DPtrPath, y_ptr: DPtrPath, transforms=None,
                 crop_h: int = 0, crop_w: int = 0):
        """Create an ImageDataset.

        Args:
            x_ptr: Pointer to input image .npy files.
            y_ptr: Pointer to annotation JSON files.
            transforms: Optional torchvision transform pipeline.
            crop_h: Center-crop height in pixels; 0 disables cropping (default 0).
            crop_w: Center-crop width in pixels; 0 disables cropping (default 0).
        """
        self.x_ptr = x_ptr
        self.y_ptr = y_ptr
        self.transforms = transforms
        self.crop_h = crop_h
        self.crop_w = crop_w

    def __getitem__(self, idx: int):
        """Load one (image, target) pair from disk.

        Images are full-frame grayscale .npy files replicated to 3 channels.
        Annotations are loaded from a JSON file with schema::

            {"boxes": [[x1,y1,x2,y2], ...],
             "labels": [int, ...],
             "masks": [<RLE dict>, ...]}

        Each per-instance mask decoded from RLE is a variable-size crop
        (box_h × box_w); it is placed into a full-frame canvas at the
        corresponding box coordinates before being handed to the model.

        When crop_h and crop_w are non-zero the raw frame is center-cropped and
        annotation boxes are translated to crop-space; boxes whose center falls
        outside the crop are discarded.

        Args:
            idx: Dataset index.

        Returns:
            Tuple of (image tensor, target dict) compatible with torchvision
            Mask R-CNN.
        """
        raw = np.load(self.x_ptr[idx])           # (H, W) uint8

        if self.crop_h > 0 and self.crop_w > 0:
            raw, x0, y0 = center_crop_frame(raw, self.crop_h, self.crop_w)
        else:
            x0, y0 = 0, 0

        # Model expects (C, H, W); replicate grayscale to 3 channels
        H, W = raw.shape
        img = np.stack([raw, raw, raw], axis=0)   # (3, H, W)

        with open(self.y_ptr[idx]) as f:
            ann = json.load(f)

        boxes_list  = ann.get("boxes",  [])
        labels_list = ann.get("labels", [])
        rles        = ann.get("masks",  [])

        if x0 != 0 or y0 != 0:
            raw_boxes = boxes_list
            inside = [
                i for i, b in enumerate(raw_boxes)
                if 0 <= (b[0] + b[2]) / 2 - x0 < W and 0 <= (b[1] + b[3]) / 2 - y0 < H
            ]
            boxes_list  = [
                [max(0., raw_boxes[i][0] - x0), max(0., raw_boxes[i][1] - y0),
                 min(float(W), raw_boxes[i][2] - x0), min(float(H), raw_boxes[i][3] - y0)]
                for i in inside
            ]
            labels_list = [labels_list[i] for i in inside]
            rles        = [rles[i]        for i in inside]

        # Decode per-instance variable-size masks and compose full-frame canvases
        decoded = decode_masks_list(rles)
        N = len(decoded)
        masks_full = np.zeros((N, H, W), dtype=np.uint8)
        for i, (m, box) in enumerate(zip(decoded, boxes_list)):
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(W, x2), min(H, y2)
            dx, dy   = x1c - x1, y1c - y1
            mh, mw   = y2c - y1c, x2c - x1c
            if mh > 0 and mw > 0:
                masks_full[i, y1c:y2c, x1c:x2c] = m[dy:dy + mh, dx:dx + mw]

        boxes  = np.array(boxes_list,  dtype=np.float32) if boxes_list  else np.zeros((0, 4), dtype=np.float32)
        # All embryos treated as a single class (hatch state classified separately)
        labels = torch.ones(len(labels_list), dtype=torch.int64)
        masks  = torch.from_numpy(masks_full)

        if boxes.shape[0] == 0:
            boxes = np.array([[0, 0, 1, 1]], dtype=np.float32)
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        # Filter out degenerate boxes (zero width or height) to avoid NaN losses
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes  = boxes[keep]
        labels = labels[keep]
        masks  = masks[keep]
        if boxes.shape[0] == 0:
            boxes  = torch.tensor([[0, 0, 1, 1]], dtype=torch.float32)
            labels = torch.ones((1,), dtype=torch.int64)
            masks  = torch.zeros((1, H, W), dtype=torch.uint8)

        area     = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd  = torch.zeros((boxes.shape[0],), dtype=torch.int64)
        image_id = idx

        img = tv_tensors.Image(img)

        target = {}
        target["boxes"]    = tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=F.get_size(img))
        target["masks"]    = tv_tensors.Mask(masks)
        target["labels"]   = labels
        target["image_id"] = image_id
        target["area"]     = area
        target["iscrowd"]  = iscrowd

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.x_ptr)

def get_train_transform(use_augmentation: bool = True) -> T.Compose:
    """Build the augmentation pipeline for training.

    Applies photometric distortion and random horizontal flip when
    use_augmentation is True. Both transforms are appropriate for
    80x80 bright-field microscopy ROIs: photometric distortion models
    session-to-session Kohler illumination drift, and horizontal flip
    is valid because C. elegans L1s have no L-R biological asymmetry.

    Args:
        use_augmentation: When False, returns only the mandatory dtype
            pipeline (same as get_test_transform).

    Returns:
        A composed transform pipeline for training samples.
    """
    transforms = []
    if use_augmentation:
        transforms.append(T.RandomPhotometricDistort(p=0.5))
        transforms.append(T.RandomHorizontalFlip(p=0.5))
        transforms.append(T.RandomVerticalFlip(p=0.5))
    transforms.append(T.ToDtype(torch.float, scale=True))
    transforms.append(T.ToPureTensor())
    return T.Compose(transforms)


def get_test_transform() -> T.Compose:
    """Build the minimal deterministic pipeline for test/validation.

    No augmentation is applied so COCO mAP numbers are stable and
    reproducible across checkpoints.

    Returns:
        A composed transform pipeline for test/validation samples.
    """
    return T.Compose([
        T.ToDtype(torch.float, scale=True),
        T.ToPureTensor(),
    ])

def collate_fn(batch):
    return tuple(zip(*batch))


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    path: str,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> None:
    """Save a full training snapshot to disk.

    Persists model weights, optimizer state, scheduler state, and the
    current epoch index so training can resume without losing momentum
    or learning-rate schedule progress.  When using mixed precision,
    the GradScaler state is also saved.

    Args:
        model: The Mask R-CNN model being trained.
        optimizer: The SGD optimizer.
        lr_scheduler: The StepLR (or similar) learning-rate scheduler.
        epoch: Zero-based index of the epoch that just completed.
        path: Destination file path for the checkpoint (.pth).
        scaler: Optional GradScaler; included in the checkpoint when provided.
    """
    checkpoint: dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': lr_scheduler.state_dict(),
    }
    if scaler is not None:
        checkpoint['scaler_state_dict'] = scaler.state_dict()
    torch.save(checkpoint, path)
    print(f'Checkpoint saved to {path} (epoch {epoch})')

def train(args):
    cfg = cfg_parse.load(args.ini)

    transform      = get_train_transform(use_augmentation=args.augment)
    transform_test = get_test_transform()

    crop_h = cfg.getint('preprocessing', 'crop_h', fallback=0)
    crop_w = cfg.getint('preprocessing', 'crop_w', fallback=0)

    dataset = ImageDataset(DPtrPath(cfg_parse.train_x(cfg)),
                           DPtrPath(cfg_parse.train_y(cfg)),
                           transforms=transform,
                           crop_h=crop_h, crop_w=crop_w)

    dataset_test = ImageDataset(DPtrPath(cfg_parse.test_x(cfg)),
                                DPtrPath(cfg_parse.test_y(cfg)),
                                transforms=transform_test,
                                crop_h=crop_h, crop_w=crop_w)

    num_classes = cfg_parse.num_classes(cfg)
    model = pretrained_model(num_classes)

    ## Mostly boiler plate code beyond here ##

    dl = torch.utils.data.DataLoader(dataset,
                                     batch_size=args.batch_size,
                                     shuffle=True,
                                     num_workers=args.num_workers,
                                     collate_fn=collate_fn)

    dl_test = torch.utils.data.DataLoader(dataset_test,
                                          batch_size=args.batch_size,
                                          shuffle=False,
                                          num_workers=args.num_workers,
                                          collate_fn=collate_fn)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print("We use the following device: ", device)
    model.to(device)

    # construct an optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr,
                                momentum=0.9, weight_decay=0.0005)

    # gradient clipping via pre-step hook (requires PyTorch >= 2.0)
    if args.grad_clip > 0.0:
        params_to_clip = params
        if hasattr(optimizer, 'register_step_pre_hook'):
            optimizer.register_step_pre_hook(
                lambda opt, _: torch.nn.utils.clip_grad_norm_(params_to_clip, args.grad_clip)
            )
        else:
            print('Warning: gradient clipping requires PyTorch >= 2.0; skipping.')

    # learning rate scheduler: decrease LR by args.lr_gamma every args.lr_step_size epochs
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                   step_size=args.lr_step_size,
                                                   gamma=args.lr_gamma)

    # mixed precision scaler (GPU only; engine.py already handles autocast/scaler logic)
    scaler: Optional[torch.cuda.amp.GradScaler] = None
    if args.mixed_precision and torch.cuda.is_available():
        scaler = torch.cuda.amp.GradScaler()
        print('Mixed precision training enabled.')

    num_epochs = args.num_epochs
    patience = args.early_stop_patience
    min_delta = args.early_stop_min_delta

    best_loss = float('inf')
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        # training for one epoch
        metric_logger = train_one_epoch(model, optimizer, dl, device, epoch, print_freq=10, scaler=scaler)
        # update the learning rate
        lr_scheduler.step()
        # evaluate on the test dataset
        evaluate(model, dl_test, device=device)

        # periodic checkpoint
        if args.checkpoint_interval > 0 and (epoch + 1) % args.checkpoint_interval == 0:
            base = os.path.splitext(cfg_parse.model_path(cfg))[0]
            save_checkpoint(model, optimizer, lr_scheduler, epoch,
                            f'{base}_epoch{epoch:03d}.pth', scaler)

        # early stopping
        if patience > 0:
            epoch_loss = metric_logger.loss.global_avg
            if epoch_loss < best_loss - min_delta:
                best_loss = epoch_loss
                epochs_without_improvement = 0
                torch.save(model.state_dict(), cfg_parse.model_path(cfg))
                print(f'[EarlyStopping] New best loss {best_loss:.4f} at epoch {epoch}; model saved.')
            else:
                epochs_without_improvement += 1
                print(f'[EarlyStopping] No improvement for {epochs_without_improvement}/{patience} epochs '
                      f'(loss={epoch_loss:.4f}, best={best_loss:.4f}).')
                if epochs_without_improvement >= patience:
                    print(f'[EarlyStopping] Stopping at epoch {epoch}.')
                    break

    if patience == 0:
        torch.save(model.state_dict(), cfg_parse.model_path(cfg))
        print(f'Saved model to {cfg_parse.model_path(cfg)}')

def viz(args):
    cfg = cfg_parse.load(args.ini)
    print(cfg_parse.train_x(cfg))
    dptr = ImageDataset(DPtrPath(cfg_parse.train_x(cfg)),DPtrPath(cfg_parse.train_y(cfg)))
    idx = np.random.randint(len(dptr))
    print(f'Showing sample {idx}/{len(dptr)-1}: {dptr.x_ptr[idx]}')
    img,target = dptr[idx]
    boxes = target["boxes"]
    fig,ax = plt.subplots(1,1)
    ax.imshow(np.squeeze(img),cmap='gray')
    for i in range(len(boxes)):
        box = boxes[i,:]
        x, y, width, height  = box[0], box[1], abs(box[2]-box[0]), abs(box[3]-box[1])
        rect = patches.Rectangle((x, y),
                         width, height,
                         linewidth = 1,
                         edgecolor = 'r',
                         facecolor = 'none')
        ax.add_patch(rect)

    plt.show()

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('mode',
                        action = 'store',
                        choices = [t for (t,o) in getmembers(sys.modules[__name__]) if isfunction(o)],
                        help = 'Function call')
    
    parser.add_argument('ini',
                        action = 'store',
                        help = 'Path to data ini file')
    

    parser.add_argument('--gpu',
                        action = 'store',
                        dest= 'gpu',
                        required = False,
                        default = -1,
                        type = int,
                        help = "GPU number"
                        )

    parser.add_argument('--batch_size',
                        action = 'store',
                        dest= 'batch_size',
                        required = False,
                        default = 5,
                        type = int,
                        help = "Batch size for training"
                        )

    parser.add_argument('-n','--num_workers',
                        action = 'store',
                        dest= 'num_workers',
                        required = False,
                        default = 4,
                        type = int,
                        help = "Number of cpu workers for training"
                        )

    parser.add_argument('-e','--num_epochs',
                        action = 'store',
                        dest= 'num_epochs',
                        required = False,
                        default = 5,
                        type = int,
                        help = "Number of training epochs"
                        )

    parser.add_argument('--lr',
                        action = 'store',
                        dest = 'lr',
                        required = False,
                        default = 0.005,
                        type = float,
                        help = "Initial learning rate for SGD optimizer"
                        )

    parser.add_argument('--lr_step_size',
                        action = 'store',
                        dest = 'lr_step_size',
                        required = False,
                        default = 3,
                        type = int,
                        help = "Decay LR every N epochs (StepLR step_size)"
                        )

    parser.add_argument('--lr_gamma',
                        action = 'store',
                        dest = 'lr_gamma',
                        required = False,
                        default = 0.1,
                        type = float,
                        help = "LR decay multiplier at each step (StepLR gamma)"
                        )

    parser.add_argument('--augment',
                        action = 'store_true',
                        dest = 'augment',
                        default = False,
                        help = "Enable training augmentation (photometric distort + random horizontal flip)"
                        )

    parser.add_argument('--mixed_precision',
                        action = 'store_true',
                        dest = 'mixed_precision',
                        default = False,
                        help = "Enable AMP mixed-precision training with GradScaler (GPU only)"
                        )

    parser.add_argument('--checkpoint_interval',
                        action = 'store',
                        dest = 'checkpoint_interval',
                        required = False,
                        default = 0,
                        type = int,
                        help = "Save a full training checkpoint every N epochs (0 = disabled)"
                        )

    parser.add_argument('--grad_clip',
                        action = 'store',
                        dest = 'grad_clip',
                        required = False,
                        default = 0.0,
                        type = float,
                        help = "Max gradient norm for clipping (0.0 = disabled; recommended: 10.0)"
                        )

    parser.add_argument('--early_stop_patience',
                        action = 'store',
                        dest = 'early_stop_patience',
                        required = False,
                        default = 0,
                        type = int,
                        help = "Stop if loss does not improve for N consecutive epochs (0 = disabled)"
                        )

    parser.add_argument('--early_stop_min_delta',
                        action = 'store',
                        dest = 'early_stop_min_delta',
                        required = False,
                        default = 1e-4,
                        type = float,
                        help = "Minimum loss decrease to count as improvement for early stopping"
                        )

    args = parser.parse_args()
    eval(args.mode + '(args)')


