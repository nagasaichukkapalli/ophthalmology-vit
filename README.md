# AI-Assisted Lymph Node Pathology Slide Analysis

> **Vision Transformer (ViT) based cancer detection in lymph node histopathology slides**

⚠️ **DISCLAIMER**: This system is developed for **educational and research purposes only**.
It is intended as a decision-support tool for academic demonstrations and is
**NOT suitable for clinical diagnosis**. Always consult a qualified pathologist.

---

## Project Overview

This project trains a Vision Transformer (ViT) model on histopathology image patches
(Camelyon16 dataset) and uses it to analyze whole lymph node slide images for cancer detection.

**Key capabilities:**
- Train a binary classifier (Tumor vs Normal) using a pre-trained ViT
- Accept a large slide image, remove background, and extract tissue patches
- Run patch-level inference and generate a cancer probability heatmap
- Interactive Streamlit web UI for uploading slides and viewing results

## Architecture

```
Input Slide Image
      │
      ▼
┌──────────────────┐
│ Background Removal│  ← OpenCV thresholding + morphology
│ & Tissue Detection│
└────────┬─────────┘
         ▼
┌──────────────────┐
│ Patch Extraction  │  ← 224×224 sliding window
│ (skip background) │
└────────┬─────────┘
         ▼
┌──────────────────┐
│ ViT Inference     │  ← vit_base_patch16_224 (timm)
│ per patch         │
└────────┬─────────┘
         ▼
┌──────────────────┐
│ Heatmap Generation│  ← probability grid → colormap overlay
│ & Slide Prediction│
└──────────────────┘
```

## Folder Structure

```
lymph_node_ai_project/
├── app.py                 # Streamlit web UI
├── train.py               # Model training pipeline
├── infer_patch.py         # Single-patch inference utility
├── slide_heatmap.py       # Slide analysis & heatmap generation
├── dataset_loader.py      # Dataset loading & preprocessing
├── utils.py               # Shared utilities & constants
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── models/                # Saved model checkpoints (.pth)
├── outputs/               # Training metrics & plots
└── dataset/
    ├── tumor/             # Tumor patch images (from Camelyon16)
    └── normal/            # Normal patch images (from Camelyon16)
```

## Setup Instructions

### 1. Prerequisites
- Python 3.9 or higher
- (Optional) NVIDIA GPU with CUDA for faster training

### 2. Create Virtual Environment
```bash
# Using venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Prepare Dataset

This project uses the **Camelyon16** dataset. You need pre-extracted 224×224 patches:

1. Download Camelyon16 from [https://camelyon16.grand-challenge.org/](https://camelyon16.grand-challenge.org/)
2. Extract tumor and normal tissue patches (or use a downsampled subset)
3. Place images in:
   - `dataset/tumor/` — tumor patch images (`.png` or `.jpg`)
   - `dataset/normal/` — normal patch images (`.png` or `.jpg`)

> **Tip**: For quick experimentation, start with 500–1000 patches per class.

### 5. Train the Model
```bash
python train.py --data_dir dataset --epochs 10 --batch_size 32 --max_samples 2000
```

Key arguments:
| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `dataset` | Path to dataset folder |
| `--epochs` | `10` | Number of training epochs |
| `--batch_size` | `32` | Batch size |
| `--lr` | `1e-4` | Learning rate |
| `--max_samples` | `0` | Max samples per class (0 = all) |

The trained model is saved to `models/best_model.pth`.

### 6. Test Single Patch Inference
```bash
python infer_patch.py --image path/to/patch.png --model models/best_model.pth
```

### 7. Generate Slide Heatmap (CLI)
```bash
python slide_heatmap.py --slide path/to/slide.jpg --model models/best_model.pth
```

### 8. Launch Streamlit UI
```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## Tech Stack

| Technology | Purpose |
|---|---|
| PyTorch | Deep learning framework |
| timm | Pre-trained Vision Transformer models |
| OpenCV | Image processing & background removal |
| scikit-learn | Train/test split, metrics |
| matplotlib / seaborn | Visualization & plots |
| Streamlit | Web-based demo interface |
| tqdm | Progress bars |

## Model Details

- **Architecture**: `vit_base_patch16_224` (Vision Transformer)
- **Pre-trained on**: ImageNet-1K
- **Fine-tuned for**: Binary classification (Tumor vs Normal)
- **Input size**: 224 × 224 × 3
- **Output**: 2-class softmax (Normal, Tumor)

## Notes

- Downsampled slide images (JPG/PNG) are used instead of raw WSI (.tif) files
  for local feasibility and faster processing.
- The `--max_samples` flag allows limiting dataset size for faster training
  on consumer hardware.
- GPU is automatically detected and used if available; otherwise, CPU is used.

---

*B.Tech Final Year Project — AI-Assisted Lymph Node Pathology Slide Analysis*
