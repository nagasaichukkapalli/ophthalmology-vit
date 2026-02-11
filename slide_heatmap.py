"""
slide_heatmap.py — Whole-slide analysis and cancer probability heatmap.

Given a large lymph node slide image (JPG/PNG or downsampled WSI):
  1. Remove background and detect tissue regions
  2. Extract 224×224 patches via sliding window
  3. Run ViT inference on each tissue patch
  4. Build a probability heatmap and overlay it on the slide
  5. Compute slide-level statistics

Usage:
    python slide_heatmap.py --slide slide.jpg --model models/best_model.pth
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from utils import get_device, get_val_transforms, ensure_dir, CLASS_NAMES
from infer_patch import load_model


# ──────────────────────────────────────────────
#  Background Removal
# ──────────────────────────────────────────────

def remove_background(image_bgr):
    """
    Create a binary tissue mask by removing the white/light background.

    Uses grayscale conversion → Otsu thresholding → morphological cleanup.

    Args:
        image_bgr: OpenCV BGR image (numpy array).

    Returns:
        tissue_mask: binary mask (255 = tissue, 0 = background).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Otsu's thresholding (inverted so tissue = foreground)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological operations to clean noise and fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    return mask


# ──────────────────────────────────────────────
#  Patch Extraction
# ──────────────────────────────────────────────

def extract_tissue_patches(image_bgr, tissue_mask, patch_size=224, stride=224,
                           tissue_threshold=0.3):
    """
    Extract patches using a sliding window approach, skipping background.

    Args:
        image_bgr: full slide image (BGR).
        tissue_mask: binary mask from remove_background().
        patch_size: height and width of each patch.
        stride: step size of the sliding window.
        tissue_threshold: minimum fraction of tissue pixels to keep a patch.

    Returns:
        patches: list of (row_idx, col_idx, patch_bgr) tuples.
        grid_shape: (num_rows, num_cols) of the patch grid.
    """
    h, w = image_bgr.shape[:2]
    patches = []

    num_rows = (h - patch_size) // stride + 1
    num_cols = (w - patch_size) // stride + 1

    for r in range(num_rows):
        for c in range(num_cols):
            y = r * stride
            x = c * stride

            # Extract mask region for this patch
            mask_patch = tissue_mask[y:y + patch_size, x:x + patch_size]
            tissue_fraction = np.count_nonzero(mask_patch) / (patch_size * patch_size)

            # Skip background-only patches
            if tissue_fraction < tissue_threshold:
                continue

            patch = image_bgr[y:y + patch_size, x:x + patch_size]
            patches.append((r, c, patch))

    return patches, (num_rows, num_cols)


# ──────────────────────────────────────────────
#  Heatmap Generation
# ──────────────────────────────────────────────

def generate_heatmap(slide_path, model, device=None, patch_size=224, stride=224,
                     tissue_threshold=0.3, batch_size=16):
    """
    Analyse a slide image and produce a cancer probability heatmap overlay.

    Args:
        slide_path: path to the slide image (JPG/PNG).
        model: trained ViT model.
        device: torch device.
        patch_size: patch dimensions.
        stride: sliding window stride.
        tissue_threshold: min tissue fraction per patch.
        batch_size: number of patches to infer in one batch.

    Returns:
        dict with keys:
            overlay       – BGR image with heatmap overlay
            heatmap       – raw heatmap image (color-mapped)
            prob_grid     – 2D numpy array of probabilities
            max_prob      – max tumor probability across patches
            avg_prob      – mean tumor probability across tissue patches
            prediction    – "Tumor Detected" or "No Tumor Detected"
            suspicious    – count of patches with prob > 0.5
            total_patches – total tissue patches analysed
            inference_sec – wall-clock inference time
    """
    if device is None:
        device = next(model.parameters()).device

    transform = get_val_transforms()

    # Read slide
    image_bgr = cv2.imread(slide_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read slide image: {slide_path}")

    # If image is smaller than patch size, resize it locally for analysis
    # (This handles the case where user uploads a low-res thumnnail/collage)
    h, w = image_bgr.shape[:2]
    if h < patch_size or w < patch_size:
        scale = max(patch_size / h, patch_size / w) * 1.5  # Scale up with margin
        new_w, new_h = int(w * scale), int(h * scale)
        print(f"[SLIDE] Upscaling small image ({w}x{h}) -> ({new_w}x{new_h})")
        image_bgr = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        h, w = new_h, new_w  # Update dims

    # Tissue detection
    tissue_mask = remove_background(image_bgr)

    # Patch extraction
    patches, (num_rows, num_cols) = extract_tissue_patches(
        image_bgr, tissue_mask, patch_size, stride, tissue_threshold
    )
    print(f"[SLIDE] Grid: {num_rows}×{num_cols} | Tissue patches: {len(patches)}")

    if len(patches) == 0:
        # No tissue found — return blank results
        h, w = image_bgr.shape[:2]
        return {
            "overlay": image_bgr.copy(),
            "heatmap": np.zeros((h, w, 3), dtype=np.uint8),
            "prob_grid": np.zeros((num_rows, num_cols)),
            "max_prob": 0.0,
            "avg_prob": 0.0,
            "prediction": "No Tumor Detected",
            "suspicious": 0,
            "total_patches": 0,
            "inference_sec": 0.0,
        }

    # ── Batch inference ──
    prob_grid = np.zeros((num_rows, num_cols), dtype=np.float32)
    model.eval()

    start = time.time()

    # Prepare all tensors
    all_tensors = []
    all_coords = []
    for r, c, patch_bgr in patches:
        patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(patch_rgb)
        tensor = transform(pil_img)
        all_tensors.append(tensor)
        all_coords.append((r, c))

    # Run in mini-batches
    for i in tqdm(range(0, len(all_tensors), batch_size), desc="Inference"):
        batch = torch.stack(all_tensors[i:i + batch_size]).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1)[:, 1]  # tumor probability

        for j, prob in enumerate(probs.cpu().numpy()):
            r, c = all_coords[i + j]
            prob_grid[r, c] = prob

    inference_time = time.time() - start

    # ── Statistics ──
    tissue_probs = prob_grid[prob_grid > 0]  # only tissue patches
    if len(tissue_probs) == 0:
        tissue_probs = np.array([0.0])

    max_prob = float(np.max(tissue_probs))
    avg_prob = float(np.mean(tissue_probs))
    suspicious = int(np.sum(tissue_probs > 0.5))

    # Slide-level prediction based on max and average
    if max_prob > 0.5 and avg_prob > 0.3:
        prediction = "Tumor Detected"
    elif max_prob > 0.7:
        prediction = "Tumor Detected"
    else:
        prediction = "No Tumor Detected"

    # ── Build heatmap overlay ──
    # Resize probability grid to slide dimensions
    h, w = image_bgr.shape[:2]
    prob_resized = cv2.resize(prob_grid, (w, h), interpolation=cv2.INTER_LINEAR)

    # Convert to 0-255 and apply colormap
    heatmap_raw = (prob_resized * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_raw, cv2.COLORMAP_JET)

    # Alpha-blend heatmap with original slide
    alpha = 0.4
    overlay = cv2.addWeighted(image_bgr, 1 - alpha, heatmap_color, alpha, 0)

    print(f"[SLIDE] Max prob: {max_prob:.4f} | Avg prob: {avg_prob:.4f}")
    print(f"[SLIDE] Suspicious patches: {suspicious}/{len(patches)}")
    print(f"[SLIDE] Prediction: {prediction}")
    print(f"[SLIDE] Inference time: {inference_time:.2f}s")

    return {
        "overlay": overlay,
        "heatmap": heatmap_color,
        "prob_grid": prob_grid,
        "max_prob": max_prob,
        "avg_prob": avg_prob,
        "prediction": prediction,
        "suspicious": suspicious,
        "total_patches": len(patches),
        "inference_sec": inference_time,
    }


# ──────────────────────────────────────────────
#  CLI Entry Point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate cancer heatmap for a lymph node slide"
    )
    parser.add_argument("--slide", type=str, required=True,
                        help="Path to the slide image (JPG/PNG)")
    parser.add_argument("--model", type=str, default="models/best_model.pth",
                        help="Path to trained model .pth")
    parser.add_argument("--output", type=str, default="outputs/heatmap_overlay.png",
                        help="Output path for the heatmap overlay image")
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=224)
    args = parser.parse_args()

    device = get_device()
    model, device = load_model(args.model, device)

    results = generate_heatmap(
        slide_path=args.slide,
        model=model,
        device=device,
        patch_size=args.patch_size,
        stride=args.stride,
    )

    ensure_dir(os.path.dirname(args.output) or ".")
    cv2.imwrite(args.output, results["overlay"])
    print(f"\n[SAVE] Heatmap overlay → {args.output}")


if __name__ == "__main__":
    main()
