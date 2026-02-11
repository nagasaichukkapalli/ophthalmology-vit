"""
utils.py — Shared utilities and constants for the Lymph Node AI project.

Provides device detection, image transforms, directory helpers,
and project-wide constants used across all modules.
"""

import os
import torch
from torchvision import transforms


# ──────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────

# ImageNet normalization statistics (used by ViT pretrained weights)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Input image size expected by ViT
IMAGE_SIZE = 224

# Class labels
CLASS_NAMES = ["Normal", "Tumor"]

# Project disclaimer
DISCLAIMER = (
    "⚠️ DISCLAIMER: This system is for educational and research purposes only. "
    "It is a decision-support tool and is NOT intended for clinical diagnosis. "
    "Always consult a qualified pathologist for medical decisions."
)


# ──────────────────────────────────────────────
#  Device Detection
# ──────────────────────────────────────────────

def get_device():
    """Return the best available torch device (CUDA GPU or CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU")
    return device


# ──────────────────────────────────────────────
#  Image Transforms
# ──────────────────────────────────────────────

def get_train_transforms():
    """Return augmentation + normalization transforms for training."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms():
    """Return normalization-only transforms for validation / inference."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ──────────────────────────────────────────────
#  Filesystem Helpers
# ──────────────────────────────────────────────

def ensure_dir(path):
    """Create a directory (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)
