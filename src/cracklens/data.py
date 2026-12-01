"""Loading of crack photos and binary masks for training and validation.

A data folder holds pairs named `<stem>.jpg` (photo) and `<stem>.png` (mask).

Quick check on a folder:
    python -m cracklens.data data/CRACK500/valcrop
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset


def load_photo(path: str | Path) -> Image.Image:
    """Opens a photo upright and in RGB.

    Use this everywhere a photo is read (training, evaluation, API), so that
    EXIF orientation is always applied the same way.

    Args:
        path: Photo file.

    Returns:
        The photo as an RGB PIL image.
    """
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def load_mask(path: str | Path) -> np.ndarray:
    """Reads a mask file as a boolean array.

    Handles both 1-bit masks (Crack500) and 0/255 8-bit masks (DeepCrack).
    Converting to "L" first matters: a 1-bit mask read directly is already
    boolean, and `> 127` on it would silently give an empty mask.

    Args:
        path: Mask file.

    Returns:
        A 2D boolean array, True where there is a crack.

    Raises:
        ValueError: If the mask has values other than 0 and 255.
    """
    mask = np.array(Image.open(path).convert("L"))
    values = np.unique(mask)
    if not np.isin(values, (0, 255)).all():
        raise ValueError(f"{path}: mask values must be 0 or 255, got {values[:10]}")
    return mask > 127


def _augment(
    image: np.ndarray, mask: np.ndarray, brightness: float
) -> tuple[np.ndarray, np.ndarray]:
    """Applies random flips and a 90-degree rotation to both, brightness to the photo.

    Args:
        image: Square photo crop, shape (S, S, 3), values 0 to 255.
        mask: Mask crop, shape (S, S).
        brightness: Largest relative brightness change, e.g. 0.2 for +/-20%.

    Returns:
        The augmented photo and mask.
    """
    # torch's generator is seeded per DataLoader worker, so runs are repeatable.
    if torch.rand(()) < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if torch.rand(()) < 0.5:
        image, mask = image[::-1], mask[::-1]
    turns = int(torch.randint(4, ()))
    image, mask = np.rot90(image, turns), np.rot90(mask, turns)
    factor = 1 + brightness * (2 * float(torch.rand(())) - 1)
    return np.clip(image * factor, 0, 255), mask


class CrackDataset(Dataset):
    """Photo and mask pairs from one folder.

    Training takes a random square crop and augments it. Otherwise the crop is
    the centre of the photo with no augmentation, so scores are repeatable.

    ponytail: the centre crop ignores the border of each photo. Good enough to
    pick a checkpoint; final scores need tiled inference on whole photos.

    Attributes:
        pairs: Sorted list of (photo path, mask path).
    """

    def __init__(
        self,
        root: str | Path,
        preprocess: Callable[[np.ndarray], np.ndarray],
        crop_size: int = 256,
        train: bool = True,
        brightness: float = 0.2,
    ) -> None:  # sourcery skip: use-named-expression
        """Finds the pairs in a folder.

        Args:
            root: Folder with `<stem>.jpg` and `<stem>.png` files.
            preprocess: Encoder normalisation, applied to an (H, W, 3) float
                array with values 0 to 255. For ResNet-34 use
                `smp.encoders.get_preprocessing_fn("resnet34", "imagenet")`.
            crop_size: Side of the square crop. Must be a multiple of 32.
            train: True for random crops and augmentation.
            brightness: Largest relative brightness change during training.

        Raises:
            ValueError: If crop_size is not a multiple of 32, or a photo or
                mask has no partner.
            FileNotFoundError: If the folder has no photos.
        """
        if crop_size <= 0 or crop_size % 32:
            raise ValueError(f"crop_size must be a multiple of 32, got {crop_size}")
        root = Path(root)
        photos = {p.stem: p for p in root.glob("*.jpg")}
        masks = {p.stem: p for p in root.glob("*.png")}
        if not photos:
            raise FileNotFoundError(f"no .jpg photos in {root}")
        unpaired = sorted(photos.keys() ^ masks.keys())
        if unpaired:
            raise ValueError(f"{len(unpaired)} files without a partner, e.g. {unpaired[:3]}")
        self.pairs = [(photos[stem], masks[stem]) for stem in sorted(photos)]
        self.preprocess = preprocess
        self.crop_size = crop_size
        self.train = train
        self.brightness = brightness

    def __len__(self) -> int:
        """Returns the number of pairs."""
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Loads one training or validation sample.

        Args:
            index: Position in `pairs`.

        Returns:
            The photo as a float32 tensor (3, S, S) and the mask as a float32
            tensor (1, S, S) with values 0 and 1.

        Raises:
            ValueError: If photo and mask sizes differ, or the photo is smaller
                than the crop.
        """
        photo_path, mask_path = self.pairs[index]
        image = np.array(load_photo(photo_path), dtype=np.float32)
        mask = load_mask(mask_path)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"{photo_path.name}: photo {image.shape[:2]} != mask {mask.shape}")

        height, width = mask.shape
        size = self.crop_size
        if min(height, width) < size:
            raise ValueError(f"{photo_path.name}: {mask.shape} is smaller than crop {size}")
        if self.train:
            top = int(torch.randint(height - size + 1, ()))
            left = int(torch.randint(width - size + 1, ()))
        else:
            top, left = (height - size) // 2, (width - size) // 2
        image = image[top : top + size, left : left + size]
        mask = mask[top : top + size, left : left + size]

        if self.train:
            image, mask = _augment(image, mask, self.brightness)

        image = self.preprocess(image).transpose(2, 0, 1)
        # ascontiguousarray: torch cannot wrap the negative strides left by flips.
        image = np.ascontiguousarray(image, dtype=np.float32)
        mask = np.ascontiguousarray(mask, dtype=np.float32)[None]
        return torch.from_numpy(image), torch.from_numpy(mask)


def make_loader(
    root: str | Path,
    preprocess: Callable[[np.ndarray], np.ndarray],
    batch_size: int,
    train: bool,
    crop_size: int = 256,
    num_workers: int = 2,
) -> DataLoader:
    """Builds a DataLoader over one folder of pairs.

    On Windows, a script that uses num_workers > 0 must start its work under
    `if __name__ == "__main__":`.

    Args:
        root: Data folder.
        preprocess: Encoder normalisation, see `CrackDataset`.
        batch_size: Samples per batch.
        train: True shuffles, augments and drops the last short batch.
        crop_size: Side of the square crop.
        num_workers: Background loading processes. 0 loads in the main process.

    Returns:
        A DataLoader yielding (photos, masks) batches.
    """
    dataset = CrackDataset(root, preprocess, crop_size=crop_size, train=train)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    data = CrackDataset(sys.argv[1], lambda x: x / 255, train=True)
    image, mask = data[0]
    assert image.shape == (3, 256, 256) and mask.shape == (1, 256, 256)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    print(f"{len(data)} pairs, first sample ok, crack share {mask.mean():.4f}")
