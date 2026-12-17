"""Train the U-Net crack segmentation model.

Usage:
    python scripts/train.py configs/train.toml
    python scripts/train.py configs/train.toml --memorise
"""

from pathlib import Path

import csv
import sys
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import tomllib
from typing import Any
import random
import numpy as np
import segmentation_models_pytorch as smp
from cracklens.losses import diceBCEloss
from cracklens.metrics import iou, precision_recall_f1, centerline_iou, false_alarm
from cracklens.data import CrackDataset, make_loader

def load_config(path: Path) -> dict:
    """Reads the training settings from a TOML file (standard library `tomllib`).

    Nothing that changes a result should be hard-coded in this script.

    Args:
        path: Config file. Expected keys: train_dir, val_dir, out_dir,
            encoder, crop_size, val_crop_size, batch_size, num_workers,
            learning_rate, epochs, seed, cutoff.

    Returns:
        The settings as a dictionary.

    Raises:
        KeyError: If a required key is missing.
    """
    required_keys = (
        "train_dir",
        "val_dir",
        "test_dir",
        "out_dir",
        "encoder",
        "crop_size",
        "val_crop_size",
        "batch_size",
        "num_workers",
        "learning_rate",
        "epochs",
        "seed",
        "cutoff",
    )
    with Path(path).open('rb') as f:
        raw_config = tomllib.load(f)

    settings: dict[str, Any] = {}
    for k, v in raw_config.items():
        if isinstance(v, dict):
            settings.update(v)
        else:
            settings[k] = v

    if missing_keys := [k for k in required_keys if k not in settings]:
        raise KeyError(f"Missing required keys in config: {missing_keys}")

    return {k: settings[k] for k in required_keys}
    


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch so a run can be repeated.

    Args:
        seed: Seed value.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: dict) -> nn.Module:
    """Builds the U-Net with an ImageNet-pretrained encoder.

    The model must output raw logits (no activation).

    Args:
        config: Training settings; uses `encoder`.

    Returns:
        The model, on the CPU.
    """
    model = smp.Unet(
        encoder_name=config["encoder"],
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    )
    return model


def compute_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Combines binary cross-entropy and Dice loss.

    BCE takes the logits. Dice takes the sigmoid of the logits.

    Args:
        logits: Model output, shape (N, 1, H, W).
        masks: Targets with values 0 and 1, same shape.

    Returns:
        A scalar loss.
    """
    score = diceBCEloss(masks, logits)
    return score
    


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> float:
    """Runs one pass over the training data with mixed precision.

    Args:
        model: Model to train, already on `device`.
        loader: Yields (photos, masks) batches.
        optimizer: Updates the model weights.
        scaler: Scales the loss so small gradients survive mixed precision.
        device: Where the batches are moved.

    Returns:
        The mean training loss per sample.
    """
    
    model.train()
    
    total_loss = 0.0
    total_samples = 0
    
    for photos, masks in loader:
        photos, masks = photos.to(device), masks.to(device)
        total_samples += photos.size(0)
        
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type):
            logits = model(photos)
            loss = compute_loss(logits, masks)
            total_loss += loss.item() * photos.size(0)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
    
    return total_loss / total_samples
        
        


def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cutoff: float,
) -> dict[str, float]:
    """Scores the model on the validation set without changing it.

    Use eval mode and no gradients. Turn each logit map into a 2D boolean mask
    (sigmoid, then `> cutoff`), score every image with `cracklens.metrics`, and
    average with the NaN cases handled the same way each time.

    Args:
        model: Trained model, already on `device`.
        loader: Validation batches.
        device: Where the batches are moved.
        cutoff: Probability above which a pixel counts as crack.

    Returns:
        Mean scores by name, e.g. {"iou": ..., "f1": ...}.
    """
    
    model.eval()
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    centerline_iou_scores = []

    for photos, masks in loader:
        photos, masks = photos.to(device), masks.to(device)
        
        with torch.no_grad():
            logits = model(photos)
            probs = torch.sigmoid(logits)
            pred_masks = (probs > cutoff).cpu().numpy()
            gt_masks = masks.bool().cpu().numpy()
            for i in range(pred_masks.shape[0]):
                pred_mask = pred_masks[i, 0]
                gt_mask= gt_masks[i, 0]
                iou_score = iou(gt_mask, pred_mask)
                precision, recall, f1_score = precision_recall_f1(gt_mask, pred_mask)
                centerline_iou_score = centerline_iou(gt_mask, pred_mask)
                

                iou_scores.append(iou_score)
                precision_scores.append(precision)
                recall_scores.append(recall)
                f1_scores.append(f1_score)
                centerline_iou_scores.append(centerline_iou_score)
                
                
                

            
    return {
        "iou": np.nanmean(iou_scores),
        "precision": np.nanmean(precision_scores),
        "recall": np.nanmean(recall_scores),
        "f1": np.nanmean(f1_scores),
        "centerline_iou": np.nanmean(centerline_iou_scores),
    }
    

def save_checkpoint(
    path: Path, model: nn.Module, config: dict, epoch: int, score: float
) -> None:
    """Saves the weights together with what produced them.

    Args:
        path: Output `.pt` file.
        model: Model whose weights are saved.
        config: Settings used for the run.
        epoch: Epoch that produced these weights.
        score: Validation score at that epoch.
    """
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "score": score,
        },
        path,
    )


def log_row(path: Path, row: dict) -> None:
    """Appends one results row to a CSV file, writing the header the first time.

    Args:
        path: CSV file.
        row: Column names and values, e.g. epoch, train loss, scores, seconds.
    """
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    


def memorise_check(config: dict) -> None:
    """Trains on 8 images to prove the pipeline can learn.

    Use 8 images that contain cracks, with augmentation off (`train=False`),
    and score on the same 8. If the model cannot reproduce them almost
    perfectly, there is a bug in the data, loss or training step.

    Args:
        config: Training settings.
    """
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CrackDataset(
        root=config["train_dir"],
        preprocess=smp.encoders.get_preprocessing_fn(config["encoder"], "imagenet"),
        crop_size=config["crop_size"],
        train=False,
    )
    
    stride = 50
    ind = []
    
    for i in range(0, len(dataset), stride):
        if dataset[i][1].sum() > 500:
            ind.append(i)
            
        if len(ind) >= 8:
            break
    if len(ind) < 8:
        raise ValueError(f"Not enough images with cracks in {config['train_dir']} only {len(ind)} found")
    
    batch = list(DataLoader(Subset(dataset, ind), batch_size=8, shuffle=False))
    
    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler(device=device.type)
    
    for epoch in range(1,1001):
        train_loss = train_one_epoch(model, batch, optimizer, scaler, device)
        if epoch % 50 == 0:
            scores = validate(model, batch, device, config["cutoff"])
            print(f"Epoch {epoch}: train loss {train_loss:.4f}, iou {scores['iou']:.3f} f1 {scores['f1']:.3f}")
    
    


def main() -> None:
    """Reads the command line and runs the memorise check or the full training.

    Full training: load the config, set the seed, build the loaders, model,
    optimiser and scaler, then for each epoch train, validate, log a row and
    keep the checkpoint with the best validation score.
    """
    config = load_config(Path("configs/train.toml"))
    
    if "--memorise" in sys.argv:
        print('Starting memorise check')
        memorise_check(config)
        return

    print('Starting full training')
    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre = smp.encoders.get_preprocessing_fn(config["encoder"], "imagenet")

    train_loader = make_loader(
        root=config["train_dir"],
        preprocess=pre,
        batch_size=config["batch_size"],
        train=True,
        crop_size=config["crop_size"],
        num_workers=config["num_workers"],
    )

    val_loader = make_loader(
        root=config["val_dir"],
        preprocess=pre,
        batch_size=config["batch_size"],
        train=False,
        crop_size=config["val_crop_size"],
        num_workers=config["num_workers"],
    )

    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler(device=device.type)

    best_score = float('-inf')

    for epoch in range(1, config["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device)
        scores = validate(model, val_loader, device, config["cutoff"])
        log_row(Path(config["out_dir"]) / "training_log.csv", {
            "epoch": epoch,
            "train_loss": train_loss,
            **scores,
        })

        if scores["iou"] > best_score:
            best_score = scores["iou"]
            print(f'{epoch} : best score {best_score:.4f}, saving checkpoint')
            save_checkpoint(
                Path(config["out_dir"]) / "best_checkpoint.pt",
                model,
                config,
                epoch,
                best_score,
            )

    save_checkpoint(
        Path(config["out_dir"]) / "final_checkpoint.pt",
        model,
        config,
        config["epochs"],
        scores["iou"],
    )


if __name__ == "__main__":
    main()
