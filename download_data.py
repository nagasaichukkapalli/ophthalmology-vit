"""
download_data.py — Download PCam dataset via Hugging Face.

Downloads the compiled PatchCamelyon dataset from Hugging Face Hub.
This is more robust than the direct GDrive link used by torchvision.
"""

import os
import argparse
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def main():
    parser = argparse.ArgumentParser(description="Download PCam via Hugging Face")
    parser.add_argument("--samples", type=int, default=0,
                        help="Limit number of samples (0 = all)")
    args = parser.parse_args()

    ensure_dir("dataset/tumor")
    ensure_dir("dataset/normal")

    print("Downloading PCam dataset from Hugging Face (this may take time)...")
    # Load the train split. This handles caching automatically.
    # Note: 'pcam' dataset structure has 'image' and 'label' keys.
    try:
        ds = load_dataset("pcam", split="train")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Try: pip install datasets huggingface_hub")
        return

    print(f"Dataset loaded. Total samples: {len(ds)}")
    
    counts = {0: 0, 1: 0}
    limit_reached = False
    
    # Iterate and save
    # PCam labels: 0=normal, 1=tumor (check description, usually 1=tumor center)
    # The 'pcam' HF dataset uses 'label' key.
    
    print("Extracting images to dataset/ folder...")
    for i, example in tqdm(enumerate(ds), total=len(ds)):
        label = example["label"]
        img = example["image"]  # PIL Image
        
        if args.samples > 0 and counts[label] >= args.samples:
            if counts[0] >= args.samples and counts[1] >= args.samples:
                break
            continue
            
        class_name = "tumor" if label == 1 else "normal"
        filename = f"dataset/{class_name}/patch_{i}.png"
        
        # Determine if we need to resize? 
        # PCam is 96x96. We save as is.
        # Check image mode
        if img.mode != "RGB":
            img = img.convert("RGB")
            
        img.save(filename)
        counts[label] += 1
        
    print(f"\nExtraction complete.")
    print(f"Saved {counts[1]} tumor patches")
    print(f"Saved {counts[0]} normal patches")

if __name__ == "__main__":
    main()
