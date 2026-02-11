import os
import shutil
import pandas as pd
import argparse
from tqdm import tqdm
from pathlib import Path

# Defaults
DEFAULT_SOURCE_ROOT = r"C:\Users\nagas\Downloads\histopathologic-cancer-detection"
DEFAULT_DEST_ROOT = "dataset"
SAMPLES_PER_CLASS = 300

def prepare_data(source_root, dest_root, samples_per_class):
    source_train_dir = os.path.join(source_root, "train")
    labels_file = os.path.join(source_root, "train_labels.csv")

    if not os.path.exists(source_train_dir):
        print(f"[ERROR] Source train directory not found: {source_train_dir}")
        return
    if not os.path.exists(labels_file):
        print(f"[ERROR] Labels file not found: {labels_file}")
        return

    print(f"[INFO] Reading labels from {labels_file}...")
    df = pd.read_csv(labels_file)
    
    # Separate by label
    df_normal = df[df['label'] == 0]
    df_tumor = df[df['label'] == 1]

    print(f"[INFO] Found {len(df_normal)} normal and {len(df_tumor)} tumor samples in CSV.")

    # Sample
    if len(df_normal) > samples_per_class:
        df_normal = df_normal.sample(n=samples_per_class, random_state=42)
    if len(df_tumor) > samples_per_class:
        df_tumor = df_tumor.sample(n=samples_per_class, random_state=42)
    
    print(f"[INFO] Selected {len(df_normal)} normal and {len(df_tumor)} tumor samples for dataset.")

    # Destination paths matching dataset_loader.py expectation
    dest_normal = os.path.join(dest_root, "normal")
    dest_tumor = os.path.join(dest_root, "tumor")

    os.makedirs(dest_normal, exist_ok=True)
    os.makedirs(dest_tumor, exist_ok=True)

    # Helper copy function
    def copy_files(dataframe, dest_dir, label_name):
        copied_count = 0
        print(f"[INFO] Copying {label_name} samples to {dest_dir}...")
        for _, row in tqdm(dataframe.iterrows(), total=len(dataframe)):
            file_id = row['id']
            # Source file might be .tif
            src_path = os.path.join(source_train_dir, f"{file_id}.tif")
            
            if not os.path.exists(src_path):
                # Try .tiff just in case, though ls output showed .tif
                src_path = os.path.join(source_train_dir, f"{file_id}.tiff")
            
            if os.path.exists(src_path):
                dst_path = os.path.join(dest_dir, f"{file_id}.tif")
                shutil.copy2(src_path, dst_path)
                copied_count += 1
            else:
                # Silent skip or warn? Warn for now but don't spam
                pass
        print(f"[INFO] Copied {copied_count} {label_name} images.")

    copy_files(df_normal, dest_normal, "normal")
    copy_files(df_tumor, dest_tumor, "tumor")

    print("[SUCCESS] Data preparation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare local PCam dataset subset")
    parser.add_argument("--source", type=str, default=DEFAULT_SOURCE_ROOT, help="Path to downloaded Kaggle dataset root")
    parser.add_argument("--dest", type=str, default=DEFAULT_DEST_ROOT, help="Project dataset directory")
    parser.add_argument("--n_samples", type=int, default=SAMPLES_PER_CLASS, help="Samples per class to copy")
    
    args = parser.parse_args()
    
    prepare_data(args.source, args.dest, args.n_samples)
