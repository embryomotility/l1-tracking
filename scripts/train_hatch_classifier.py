#!/usr/bin/env python3
"""
@name: train_hatch_classifier.py
@description:
    Two-stage fine-tuning of a ResNet-18 binary classifier for embryo hatch
    detection.  Input: 80x80 single-channel (grayscale) ROI crops.
    Output classes: 0=unhatched, 1=hatching.

    Stage 1: backbone frozen, only the classification head is trained.
    Stage 2: full network fine-tuned at a lower learning rate.

    Weighted cross-entropy is applied automatically to handle the class
    imbalance between unhatched and hatching embryos.

Usage
-----
    python train_hatch_classifier.py \\
        --data_dir /path/to/hatch_classifier \\
        --out_path models/hatch_classifier.pth \\
        [--device cuda] [--batch_size 64] [--val_frac 0.15]

    Expects <data_dir>/train_crops.npy, <data_dir>/train_labels.npy.
    Optionally uses <data_dir>/test_crops.npy + test_labels.npy for
    final evaluation.

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.models as tv_models
import torchvision.transforms.functional as TF
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HatchDataset(Dataset):
    """Grayscale 80x80 ROI crop dataset for hatch binary classification.

    Parameters
    ----------
    crops : np.ndarray, shape (N, H, W), dtype uint8
        Grayscale crop stack.
    labels : np.ndarray, shape (N,), dtype uint8
        Binary labels (0=unhatched, 1=hatching).
    augment : bool
        Apply random horizontal/vertical flip augmentation (default False).
    """

    def __init__(
        self,
        crops: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.crops = crops
        self.labels = labels.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (image_tensor [3,H,W] float32, label scalar long)."""
        crop = self.crops[idx]  # (H, W) uint8
        img = TF.to_tensor(crop)  # (1, H, W) float32 in [0,1]
        if self.augment:
            if torch.rand(1).item() > 0.5:
                img = TF.hflip(img)
            if torch.rand(1).item() > 0.5:
                img = TF.vflip(img)
        # Replicate to 3 channels for ImageNet-pretrained backbone
        img = img.repeat(3, 1, 1)
        return img, torch.tensor(self.labels[idx], dtype=torch.long)

    def class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for weighted cross-entropy.

        Returns
        -------
        torch.Tensor, shape (2,)
            Weight per class.
        """
        counts = np.bincount(self.labels, minlength=2).astype(np.float32)
        weights = 1.0 / np.where(counts > 0, counts, 1.0)
        weights /= weights.sum()
        return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class HatchClassifier(nn.Module):
    """ResNet-18 binary hatch classifier with frozen/unfrozen backbone support.

    Parameters
    ----------
    pretrained : bool
        Initialise backbone with ImageNet weights (default True).
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        # Keep all layers except the final classifier
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # → (B, 512, 1, 1)
        self.classifier = nn.Linear(512, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning class logits.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 3, H, W)

        Returns
        -------
        torch.Tensor, shape (B, 2)
        """
        feats = self.features(x).flatten(1)
        return self.classifier(feats)

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters; only the classifier head is trained."""
        for p in self.features.parameters():
            p.requires_grad = False
        for p in self.classifier.parameters():
            p.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for p in self.parameters():
            p.requires_grad = True


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation loss stops improving.

    Parameters
    ----------
    patience : int
        Number of epochs without improvement before stopping.
    checkpoint_path : Path
        Where to save the best model weights.
    """

    def __init__(self, patience: int, checkpoint_path: Path) -> None:
        self.patience = patience
        self.checkpoint_path = checkpoint_path
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0

    def step(self, val_loss: float, model: HatchClassifier) -> bool:
        """Check for improvement; save model if improved.

        Parameters
        ----------
        val_loss : float
        model : HatchClassifier

        Returns
        -------
        bool
            True if training should stop.
        """
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.epochs_no_improve = 0
            torch.save(model.state_dict(), self.checkpoint_path)
            return False
        self.epochs_no_improve += 1
        return self.epochs_no_improve >= self.patience


class MetricsLogger:
    """Append per-epoch train/val metrics to a CSV file.

    Parameters
    ----------
    path : Path
        Output CSV path.
    """

    COLUMNS = ['epoch', 'train_loss', 'val_loss', 'val_acc', 'val_acc_0', 'val_acc_1']

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='') as fh:
            csv.writer(fh).writerow(self.COLUMNS)

    def log(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        metrics: dict,
    ) -> None:
        """Append one row to the CSV.

        Parameters
        ----------
        epoch : int
        train_loss : float
        val_loss : float
        metrics : dict
            Must contain keys ``acc``, ``acc_0``, ``acc_1``.
        """
        row = [
            epoch,
            f'{train_loss:.6f}',
            f'{val_loss:.6f}',
            f'{metrics["acc"]:.4f}',
            f'{metrics["acc_0"]:.4f}',
            f'{metrics["acc_1"]:.4f}',
        ]
        with open(self.path, 'a', newline='') as fh:
            csv.writer(fh).writerow(row)


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------

def _compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Compute overall and per-class accuracy.

    Parameters
    ----------
    logits : torch.Tensor, shape (N, 2)
    labels : torch.Tensor, shape (N,)

    Returns
    -------
    dict with keys acc, acc_0, acc_1
    """
    preds = logits.argmax(dim=1)
    correct = preds == labels
    metrics = {'acc': correct.float().mean().item()}
    for c in range(2):
        mask = labels == c
        metrics[f'acc_{c}'] = correct[mask].float().mean().item() if mask.sum() > 0 else float('nan')
    return metrics


def _train_epoch(
    model: HatchClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch and return mean loss.

    Parameters
    ----------
    model : HatchClassifier
    loader : DataLoader
    optimizer : torch.optim.Optimizer
    criterion : nn.Module
    device : torch.device

    Returns
    -------
    float
        Mean loss over the epoch.
    """
    model.train()
    total = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def _validate(
    model: HatchClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    """Validate and return (mean_loss, metrics_dict).

    Parameters
    ----------
    model : HatchClassifier
    loader : DataLoader
    criterion : nn.Module
    device : torch.device

    Returns
    -------
    tuple[float, dict]
    """
    model.eval()
    total = 0.0
    all_logits, all_labels = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        total += criterion(logits, labels).item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    val_loss = total / len(loader)
    metrics = _compute_metrics(torch.cat(all_logits), torch.cat(all_labels))
    return val_loss, metrics


def _run_stage(
    stage: int,
    model: HatchClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int,
    patience: int,
    class_weights: torch.Tensor,
    checkpoint_path: Path,
    log_path: Path,
) -> None:
    """Train one stage (frozen backbone or full fine-tune).

    Parameters
    ----------
    stage : int
        1 = frozen backbone, 2 = full fine-tune.
    model : HatchClassifier
    train_loader : DataLoader
    val_loader : DataLoader
    device : torch.device
    max_epochs : int
    patience : int
    class_weights : torch.Tensor, shape (2,)
    checkpoint_path : Path
    log_path : Path
    """
    if stage == 1:
        model.freeze_backbone()
        lr = 1e-3
    else:
        model.unfreeze_backbone()
        lr = 1e-4

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\nStage {stage} | trainable params: {n_params:,} | lr: {lr}')

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    stopper = EarlyStopping(patience, checkpoint_path)
    logger = MetricsLogger(log_path)

    for epoch in range(1, max_epochs + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, metrics = _validate(model, val_loader, criterion, device)
        logger.log(epoch, train_loss, val_loss, metrics)
        print(
            f'  Epoch {epoch:03d} | train {train_loss:.4f} | '
            f'val {val_loss:.4f} | acc {metrics["acc"]:.3f} | '
            f'acc_0 {metrics["acc_0"]:.3f} | acc_1 {metrics["acc_1"]:.3f}'
        )
        if stopper.step(val_loss, model):
            print(f'  Early stopping at epoch {epoch}')
            break

    print(f'  Best val loss: {stopper.best_val_loss:.4f}')
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    data_dir: str,
    out_path: str,
    device: str,
    batch_size: int,
    val_frac: float,
    max_epochs_s1: int,
    max_epochs_s2: int,
    patience: int,
    seed: int,
) -> None:
    """Load crops, train two-stage ResNet-18 classifier, save final weights.

    Parameters
    ----------
    data_dir : str
        Directory containing train_crops.npy and train_labels.npy.
    out_path : str
        Path for the final saved model weights (``.pth``).
    device : str
        Torch device string, e.g. ``'cuda'`` or ``'cpu'``.
    batch_size : int
    val_frac : float
        Fraction of training data to use for validation.
    max_epochs_s1 : int
        Maximum epochs for stage 1 (frozen backbone).
    max_epochs_s2 : int
        Maximum epochs for stage 2 (full fine-tune).
    patience : int
        Early stopping patience.
    seed : int
        RNG seed for train/val split.
    """
    dev = torch.device(device if device != 'auto'
                       else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'Device: {dev}')

    data_path = Path(data_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    crops = np.load(str(data_path / 'train_crops.npy'))
    labels = np.load(str(data_path / 'train_labels.npy'))
    print(f'Loaded {len(labels)} samples | '
          f'hatching: {(labels==1).sum()} ({100*(labels==1).mean():.1f}%)')

    full_dataset = HatchDataset(crops, labels, augment=True)
    n_val = max(1, int(len(full_dataset) * val_frac))
    n_train = len(full_dataset) - n_val
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val], generator=gen)
    # Disable augment on validation split
    val_ds.dataset = HatchDataset(crops, labels, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    class_weights = full_dataset.class_weights()
    print(f'Class weights: {class_weights.tolist()}')

    model = HatchClassifier(pretrained=True).to(dev)
    ckpt_dir = out.parent / 'checkpoints'
    log_dir = out.parent / 'logs'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    _run_stage(
        stage=1, model=model,
        train_loader=train_loader, val_loader=val_loader, device=dev,
        max_epochs=max_epochs_s1, patience=patience,
        class_weights=class_weights,
        checkpoint_path=ckpt_dir / 'hatch_s1_best.pth',
        log_path=log_dir / 'hatch_s1_metrics.csv',
    )
    _run_stage(
        stage=2, model=model,
        train_loader=train_loader, val_loader=val_loader, device=dev,
        max_epochs=max_epochs_s2, patience=patience,
        class_weights=class_weights,
        checkpoint_path=ckpt_dir / 'hatch_s2_best.pth',
        log_path=log_dir / 'hatch_s2_metrics.csv',
    )

    torch.save(model.state_dict(), str(out))
    print(f'\nFinal weights saved to: {out}')

    # Optional test-set evaluation
    test_crops_path = data_path / 'test_crops.npy'
    test_labels_path = data_path / 'test_labels.npy'
    if test_crops_path.exists() and test_labels_path.exists():
        test_crops = np.load(str(test_crops_path))
        test_labels = np.load(str(test_labels_path))
        test_ds = HatchDataset(test_crops, test_labels, augment=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=4)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(dev))
        test_loss, test_metrics = _validate(model, test_loader, criterion, dev)
        print(
            f'Test | loss {test_loss:.4f} | acc {test_metrics["acc"]:.3f} | '
            f'acc_0 {test_metrics["acc_0"]:.3f} | acc_1 {test_metrics["acc_1"]:.3f}'
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', required=True,
                        help='Dir with train_crops.npy and train_labels.npy')
    parser.add_argument('--out_path', required=True,
                        help='Path to save final model weights (.pth)')
    parser.add_argument('--device', default='auto',
                        help='Torch device (default: auto)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--val_frac', type=float, default=0.15,
                        help='Fraction of train data for validation (default: 0.15)')
    parser.add_argument('--max_epochs_s1', type=int, default=30,
                        help='Max epochs for stage 1 (default: 30)')
    parser.add_argument('--max_epochs_s2', type=int, default=50,
                        help='Max epochs for stage 2 (default: 50)')
    parser.add_argument('--patience', type=int, default=7,
                        help='Early stopping patience (default: 7)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(
        data_dir=args.data_dir,
        out_path=args.out_path,
        device=args.device,
        batch_size=args.batch_size,
        val_frac=args.val_frac,
        max_epochs_s1=args.max_epochs_s1,
        max_epochs_s2=args.max_epochs_s2,
        patience=args.patience,
        seed=args.seed,
    )
