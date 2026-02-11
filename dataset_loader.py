"""
dataset_loader.py — Dataset loading and preprocessing for lymph node patches.

Reads labelled histopathology patches from a folder structure:
    dataset/
      tumor/   ← tumor patch images
      normal/  ← normal patch images

Provides a PyTorch Dataset and DataLoader factory with stratified splitting.
"""

import os
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from utils import get_train_transforms, get_val_transforms

# Supported image extensions
_IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_image(filename):
    """Check if a filename has a recognised image extension."""
    return os.path.splitext(filename)[1].lower() in _IMG_EXTENSIONS


# ──────────────────────────────────────────────
#  Dataset Class
# ──────────────────────────────────────────────

class LymphNodePatchDataset(Dataset):
    """
    PyTorch dataset for lymph node histopathology patches.

    Args:
        image_paths: list of absolute paths to patch images.
        labels: list of integer labels (0 = Normal, 1 = Tumor).
        transform: torchvision transform pipeline.
    """

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


# ──────────────────────────────────────────────
#  Data Loader Factory
# ──────────────────────────────────────────────

def get_data_loaders(data_dir, batch_size=32, val_split=0.2, max_samples=0,
                     num_workers=0, seed=42):
    """
    Build train and validation DataLoaders from a directory of patches.

    Args:
        data_dir: root directory containing 'tumor/' and 'normal/' subfolders.
        batch_size: mini-batch size.
        val_split: fraction of data reserved for validation.
        max_samples: maximum number of samples per class (0 = use all).
        num_workers: DataLoader worker processes.
        seed: random seed for reproducibility.

    Returns:
        (train_loader, val_loader, class_counts)
    """
    tumor_dir = os.path.join(data_dir, "tumor")
    normal_dir = os.path.join(data_dir, "normal")

    # Collect image paths and labels
    tumor_paths = [
        os.path.join(tumor_dir, f)
        for f in sorted(os.listdir(tumor_dir)) if _is_image(f)
    ]
    normal_paths = [
        os.path.join(normal_dir, f)
        for f in sorted(os.listdir(normal_dir)) if _is_image(f)
    ]

    # Optionally limit dataset size for faster training
    if max_samples > 0:
        random.seed(seed)
        if len(tumor_paths) > max_samples:
            tumor_paths = random.sample(tumor_paths, max_samples)
        if len(normal_paths) > max_samples:
            normal_paths = random.sample(normal_paths, max_samples)

    all_paths = tumor_paths + normal_paths
    all_labels = [1] * len(tumor_paths) + [0] * len(normal_paths)

    print(f"[DATA] Tumor patches : {len(tumor_paths)}")
    print(f"[DATA] Normal patches: {len(normal_paths)}")
    print(f"[DATA] Total patches : {len(all_paths)}")

    if len(all_paths) == 0:
        raise FileNotFoundError(
            f"No images found in {data_dir}. "
            "Please place patches in 'tumor/' and 'normal/' subfolders."
        )

    # Stratified train/validation split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_paths, all_labels,
        test_size=val_split,
        stratify=all_labels,
        random_state=seed,
    )

    # Build datasets
    train_dataset = LymphNodePatchDataset(
        train_paths, train_labels, transform=get_train_transforms()
    )
    val_dataset = LymphNodePatchDataset(
        val_paths, val_labels, transform=get_val_transforms()
    )

    # Build dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    class_counts = {"tumor": len(tumor_paths), "normal": len(normal_paths)}
    return train_loader, val_loader, class_counts
