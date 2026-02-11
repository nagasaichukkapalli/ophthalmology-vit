"""
infer_patch.py — Single-patch inference using a trained ViT model.

Loads a saved model checkpoint and predicts whether a histopathology
patch is Tumor or Normal, with a confidence score.

Usage:
    python infer_patch.py --image patch.png --model models/best_model.pth
"""

import argparse
import torch
import timm
from PIL import Image

from utils import get_device, get_val_transforms, CLASS_NAMES


# ──────────────────────────────────────────────
#  Model Loading
# ──────────────────────────────────────────────

def load_model(model_path, device=None):
    """
    Instantiate a ResNet18 model and load trained weights.

    Args:
        model_path: path to the .pth state dict file.
        device: torch device (auto-detected if None).

    Returns:
        (model, device)
    """
    if device is None:
        device = get_device()

    model = timm.create_model(
        "resnet18", pretrained=False, num_classes=2
    )
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"[MODEL] Loaded ResNet18 weights from {model_path}")
    return model, device


# ──────────────────────────────────────────────
#  Patch Prediction
# ──────────────────────────────────────────────

def predict_patch(model, image_path, device=None):
    """
    Predict class and tumor probability for a single patch image.

    Args:
        model: trained ViT model (eval mode).
        image_path: path to a 224×224 patch image.
        device: torch device.

    Returns:
        (predicted_class_name, tumor_probability)
    """
    if device is None:
        device = next(model.parameters()).device

    transform = get_val_transforms()
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, 224, 224]

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        tumor_prob = probs[0, 1].item()      # probability of class 1 (Tumor)
        pred_idx = torch.argmax(probs, dim=1).item()

    pred_class = CLASS_NAMES[pred_idx]
    return pred_class, tumor_prob


def predict_patch_from_tensor(model, img_tensor, device):
    """
    Predict tumor probability from an already-transformed image tensor.

    Args:
        model: trained ViT model.
        img_tensor: tensor of shape [1, 3, 224, 224].
        device: torch device.

    Returns:
        tumor_probability (float)
    """
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)
        tumor_prob = probs[0, 1].item()
    return tumor_prob


# ──────────────────────────────────────────────
#  CLI Entry Point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Predict a single patch")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to a patch image")
    parser.add_argument("--model", type=str, default="models/best_model_colab.pth",
                        help="Path to trained model .pth")
    args = parser.parse_args()

    model, device = load_model(args.model)
    pred_class, tumor_prob = predict_patch(model, args.image, device)

    print(f"\n{'='*40}")
    print(f"  Image   : {args.image}")
    print(f"  Class   : {pred_class}")
    print(f"  Tumor P : {tumor_prob:.4f}")
    print(f"{'='*40}")


if __name__ == "__main__":
    main()
