import os
import glob
import numpy as np
from PIL import Image

def analyze_images(folder_name, label):
    path = os.path.join("dataset", folder_name)
    files = glob.glob(os.path.join(path, "*.png")) + glob.glob(os.path.join(path, "*.tif"))
    
    print(f"\n--- Analyzing {label} ({len(files)} files found) ---")
    if not files:
        print("No files found!")
        return

    # Sample 5 images
    sample_files = files[:5]
    for f in sample_files:
        try:
            img = Image.open(f)
            img_arr = np.array(img)
            print(f"File: {os.path.basename(f)}")
            print(f"  Shape: {img_arr.shape}")
            print(f"  Mean: {img_arr.mean():.2f}, Std: {img_arr.std():.2f}")
            print(f"  Min: {img_arr.min()}, Max: {img_arr.max()}")
            
            # Check if image is potentially empty or noise
            if img_arr.std() < 5:
                print("  WARNING: Low contrast (potentially blank/solid color)")
            elif img_arr.mean() < 10 or img_arr.mean() > 245:
                print("  WARNING: Extreme brightness (potentially all black or white)")
                
        except Exception as e:
            print(f"Error reading {f}: {e}")

if __name__ == "__main__":
    analyze_images("normal", "Normal")
    analyze_images("tumor", "Tumor")
