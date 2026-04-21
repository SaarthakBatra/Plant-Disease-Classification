# 🌿 Plant Disease Classification — Hybrid EfficientNetV2B3 + ViT-Base

> A cascaded deep learning system for multi-class plant disease detection, combining the spatial feature extraction of EfficientNetV2B3 with the global context modeling of Vision Transformer (ViT-Base) via a learned soft ensemble.

Kaggle - https://www.kaggle.com/code/saarthakbatra/plant-disease-classification
---

## 📌 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Training Pipeline](#training-pipeline)
- [Results](#results)
- [Explainability](#explainability)
- [ONNX Export](#onnx-export)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Dependencies](#dependencies)
- [Acknowledgements](#acknowledgements)

---

## Overview

Plant diseases are a major threat to global food security. This project presents a **hybrid CNN-Transformer architecture** that achieves **~97.7% test accuracy** across **42 plant disease classes** by fusing convolutional and attention-based representations.

Key highlights:
- **Hybrid architecture**: EfficientNetV2B3 (CNN backbone) + ViT-Base (Transformer) connected via a learnable `CNNTokenAdapter`
- **Multi-dataset training**: Trained and domain-adapted across PlantVillage, PlantDoc, and Tomato-Village datasets (~61,000+ images)
- **Cascaded multi-stage training**: Three-stage curriculum (CNN pre-training → ViT cascade → domain adaptation)
- **Soft ensemble**: Learned scalar weights (`w1`, `w2`) blend CNN and ViT logits via softmax gating
- **Explainability**: GradCAM visualizations for model interpretability
- **Deployment-ready**: Full ONNX export pipeline included

---

## Architecture

```
Input Image (224×224×3)
        │
        ▼
┌─────────────────────┐
│   EfficientNetV2B3  │  ← Pretrained on ImageNet (timm)
│   Feature Map       │  → (B, 1536, 7, 7)
│   + CNN Classifier  │  → logits_cnn
└────────┬────────────┘
         │ Feature Map
         ▼
┌─────────────────────┐
│  CNNTokenAdapter    │  ← Projects spatial tokens: (B, 49, 768)
│  (Linear + LayerNorm)│
└────────┬────────────┘
         │ Token Sequence
         ▼
┌─────────────────────┐
│  ViT-Base Encoder   │  ← google/vit-base-patch16-224-in21k
│  (Interpolated Pos  │  → [CLS] token → logits_vit
│   Embeddings: 50)   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Soft Ensemble      │  ← Learned w1, w2 via softmax gating
│  logits = w1·CNN    │
│         + w2·ViT    │
└─────────────────────┘
         │
         ▼
    42-class Prediction
```

### Key Components

| Component | Details |
|---|---|
| CNN Backbone | `tf_efficientnetv2_b3` via `timm`, pretrained ImageNet |
| Transformer | `google/vit-base-patch16-224-in21k` via HuggingFace |
| Token Adapter | Linear projection (1536 → 768) + LayerNorm, 49 spatial tokens |
| Position Embeddings | Bilinear interpolation from 197 → 50 positions |
| Ensemble | Soft gating with learnable `w1`, `w2` (softmax-normalized) |
| Total Parameters | ~100.4 Million |

---

## Datasets

Three public Kaggle datasets are unified under a canonical label space:

| Dataset | Source | Samples | Split Strategy |
|---|---|---|---|
| **PlantVillage** | `abdallahalidev/plantvillage-dataset` | ~54,306 | Stratified 70/10/20 |
| **PlantDoc** | `nirmalsankalana/plantdoc-dataset` | ~2,920 | Pre-split (train/test), 15% val from train |
| **Tomato-Village** | `mamtag/tomato-village` (Variant-a) | ~4,463 | Pre-split (train/val/test) |

**Label Unification**: Raw class names from all three datasets are mapped to 42 canonical labels (e.g., `TomatoBacterialspot` → `TomatoBacterialSpot`, `Tomatoleafbacterialspot` → `TomatoBacterialSpot`). An adaptive frequency threshold (min. 100 samples) drops rare classes. 2 classes were dropped: `TomatoTwoSpottedSpiderMitesLeaf` and `TomatoPotassiumDeficiency`.

**Final unified label space: 42 classes** spanning Apple, Bell Pepper, Blueberry, Cherry, Citrus, Corn, Grape, Peach, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.

---

## Training Pipeline

Training follows a **three-stage curriculum** designed to first build strong CNN features, then align the ViT to those features, and finally adapt to real-world domain distribution:

### Stage 1a — EfficientNet Pre-training
- **Data**: PlantVillage + PlantDoc (train splits)
- **Epochs**: 10 | **LR**: 3e-4 | **Mode**: CNN-only (`forward(mode='cnn_only')`)
- **Loss**: Cross-Entropy with class-frequency-weighted sampling
- **Scheduler**: Cosine annealing with 10% linear warmup
- **Early stopping patience**: 3

### Stage 1b — ViT Cascade Training
- **Data**: PlantVillage + PlantDoc + Tomato-Village (train splits)
- **Epochs**: 15 | **LR**: 1e-4
- **Mode**: Full hybrid (EfficientNet frozen partially, ViT + adapter trained)
- **Loss**: Joint loss = `L(ensemble) + 0.4·L(CNN) + 0.4·L(ViT)`
- **Augmentation**: MixUp (α=0.4) + CutMix (α=1.0) with 50% probability

### Stage 2 — Domain Adaptation
- **Data**: Tomato-Village + PlantDoc + 10% PlantVillage rehearsal buffer
- **Epochs**: 20 | **LR**: 5e-5 (EfficientNet LR: 1e-6)
- **Strategy**: Continual learning with rehearsal to prevent catastrophic forgetting on PlantVillage
- **Early stopping patience**: 5

### Augmentation Strategy
- `RandAugment` (num_ops=2, magnitude=9)
- Random horizontal flip
- MixUp + CutMix (interleaved randomly at 50/50 probability)
- ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

---

## Results

| Metric | Value |
|---|---|
| **Test Accuracy** | **~98%** |
| **Classes** | 42 |
| **Total Training Images** | ~61,689 |
| **Model Parameters** | ~100.4M |

> Evaluated on the combined held-out test set (PlantVillage 20% split + PlantDoc test + Tomato-Village test).

---

## Explainability

GradCAM visualizations are generated for a random sample of 16 test images to highlight the image regions that most influence the model's predictions. This is critical for agricultural applications where practitioners need to understand *why* a disease is predicted — not just *what* is predicted.

The `grad-cam` library is used with the EfficientNetV2B3 backbone as the target layer.

---

## ONNX Export

The trained model is exported to ONNX format for cross-platform inference deployment (edge devices, REST APIs, mobile):

```python
torch.onnx.export(
    model,
    dummy_input,           # (1, 3, 224, 224)
    "plant_disease_model.onnx",
    opset_version=17,
    input_names=["pixel_values"],
    output_names=["logits"],
    dynamic_axes={"pixel_values": {0: "batch_size"}}
)
```

Runtime inference is validated using `onnxruntime` to confirm output parity with the PyTorch model.

---

## Repository Structure

```
plant-disease-classification/
│
├── plantdiseaseclassificationv2.ipynb   # Main notebook (end-to-end pipeline)
│
├── README.md                            # This file
│
└── assets/                              # (Optional) GradCAM visualizations, plots
```

> **Note**: Model weights are not included in this repository. The notebook is designed to run on Kaggle with the three datasets attached as input data sources (see Getting Started).

---

## Getting Started

This project is designed to run on **Kaggle Notebooks** with GPU acceleration (P100/T4).

### 1. Set Up Kaggle Datasets

Attach the following datasets to your Kaggle notebook:

| Dataset | Kaggle Slug |
|---|---|
| PlantVillage | `abdallahalidev/plantvillage-dataset` |
| PlantDoc | `nirmalsankalana/plantdoc-dataset` |
| Tomato-Village (Variant-a) | `mamtag/tomato-village` |

### 2. Run the Notebook

Open `plantdiseaseclassificationv2.ipynb` in Kaggle and run all cells sequentially. The notebook will:

1. Install dependencies
2. Verify dataset paths
3. Build the unified label space (42 classes)
4. Prepare stratified train/val/test splits
5. Build the hybrid model (~100M parameters)
6. Execute the 3-stage training pipeline
7. Evaluate on the combined test set
8. Generate GradCAM visualizations
9. Export the model to ONNX

### 3. Local / Colab Adaptation

To run locally or on Google Colab, update the dataset path constants at the top of the configuration cell:

```python
PLANTVILLAGE_DIR = "/path/to/plantvillage-dataset"
PLANTDOC_DIR     = "/path/to/plantdoc-dataset"
TOMATOVILLAGE_DIR = "/path/to/tomato-village"
CHECKPOINT_DIR   = "./checkpoints"
OUTPUT_DIR       = "./outputs"
```

---

## Dependencies

```bash
pip install timm transformers datasets evaluate grad-cam scikit-learn \
            onnxruntime onnxscript onnx matplotlib nbformat torch torchvision
```

| Package | Purpose |
|---|---|
| `timm` | EfficientNetV2B3 pretrained backbone |
| `transformers` | ViT-Base model + Trainer API |
| `datasets` | HuggingFace dataset loading and preprocessing |
| `grad-cam` | GradCAM explainability visualizations |
| `onnx` + `onnxruntime` | Model export and inference validation |
| `scikit-learn` | Stratified splits, accuracy/F1 metrics |
| `torch` + `torchvision` | Core deep learning framework and augmentation |

> Python ≥ 3.9 | PyTorch ≥ 2.0 | CUDA recommended

---

## Acknowledgements

- **PlantVillage Dataset** — Hughes & Salathé (2015), Penn State University
- **PlantDoc Dataset** — Singh et al. (2020)
- **Tomato-Village Dataset** — Kaggle community contributor `mamtag`
- **EfficientNetV2** — Tan & Le (2021), Google Brain — via `timm`
- **Vision Transformer (ViT)** — Dosovitskiy et al. (2020), Google Research — via HuggingFace Transformers (`google/vit-base-patch16-224-in21k`)

---

*Built for research and agricultural AI applications. Contributions and issue reports are welcome.*
