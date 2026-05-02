# Hybrid CNN-Attention for Network Intrusion Detection

A PyTorch implementation of a hybrid deep learning model that combines **1D Convolutional Neural Networks** with **Feature Self-Attention**, **Efficient Channel Attention (ECA)**, and **CBAM** for multi-class network intrusion detection on the NSL-KDD dataset. Evaluated with 10-fold Stratified K-Fold Cross-Validation, achieving **99.24% overall accuracy** and an **MCC of 0.9872**.

---

## Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Training Details](#training-details)
- [Results](#results)
- [Limitations](#limitations)
- [How to Run](#how-to-run)
- [Requirements](#requirements)

---

## Overview

Network intrusion detection is a critical task in cybersecurity — identifying whether network traffic is normal or belongs to one of several attack categories. This project frames it as a 5-class classification problem on the NSL-KDD benchmark dataset.

The core idea is to treat the tabular network traffic features as a 1D sequence and pass them through a staged pipeline of attention and convolution: global feature relationships are first captured via multi-head self-attention, followed by two convolutional blocks each refined by a dedicated attention mechanism (ECA and CBAM respectively). Class imbalance is addressed using a custom **EQLv2 (Equalization Loss v2)** implementation, and the pipeline is validated rigorously with 10-fold stratified cross-validation.

---

## Model Architecture

The input is a tabular feature vector (122 features after one-hot encoding) which is reshaped into a `(Batch, 1, Features)` tensor to be treated as a 1D signal.

```
Input (B, 1, 122)
        │
        ▼
Feature Self-Attention (Multi-Head, 8 heads)
  - Projects each feature dim → embed_dim (64)
  - Multi-head self-attention across feature positions
  - Projects back → (B, 1, 122)
        │
        ▼
Conv1D Block 1 — 64 filters, kernel=64, same padding → ReLU
        │
        ▼
ECA Block (Efficient Channel Attention)
  - AdaptiveAvgPool1d squeezes spatial dim
  - 1D Conv (k=3) across channels — no FC, no dim reduction
  - Sigmoid gating → channel-wise recalibration
        │
        ▼
Conv1D Block 2 — 128 filters, kernel=64, same padding → ReLU
        │
        ▼
CBAM Block (Convolutional Block Attention Module)
  - Channel Attention: Avg + Max pool → shared MLP → Sigmoid
  - Spatial Attention: Avg + Max across channels → Conv1d → Sigmoid
        │
        ▼
AdaptiveAvgPool1d → Flatten
        │
        ▼
MLP Head: Linear(128→64) → ReLU → Dropout(0.5) → Linear(64→5)
```

**Why this combination?** The model uses three complementary attention mechanisms at different stages. Feature Self-Attention captures global dependencies across all 122 input features before any convolution. ECA then performs lightweight channel recalibration after the first conv block without any dimensionality reduction (unlike SE blocks). CBAM after the second conv block applies both channel and spatial attention sequentially, giving the model a richer feature refinement step before the classifier.

---

## Dataset

**NSL-KDD** is a refined version of the KDD Cup 1999 dataset, widely used as a benchmark for network intrusion detection systems.

| Split | Samples |
|-------|---------|
| Training (KDDTrain+) | 125,973 |
| Testing (KDDTest+) | 22,544 |

The raw labels are grouped into 5 classes:

| Class | Description | Train Samples |
|-------|-------------|---------------|
| Normal | Benign traffic | 67,342 |
| DOS | Denial of Service attacks | 45,927 |
| Probe | Surveillance / scanning attacks | 11,656 |
| R2L | Remote to Local attacks | 995 |
| U2R | User to Root privilege escalation | 52 |

**Preprocessing:**
- Categorical features (`protocol_type`, `service`, `flag`) encoded via One-Hot Encoding
- Labels encoded with `LabelEncoder`
- Features scaled with `MinMaxScaler` (fit on train, transform on val/test per fold)
- Class imbalance handled via a custom **EQLv2Softmax** loss during training

**Dataset:** Download the NSL-KDD dataset (`KDDTrain+.txt` and `KDDTest+.txt`) and set up the paths as described in [How to Run](#how-to-run).

---

## Training Details

| Parameter | Value |
|-----------|-------|
| Cross-validation | 10-fold Stratified K-Fold |
| Validation split (within fold) | 10% of training fold |
| Batch size | 200 |
| Optimizer | Adam (lr = 0.0004) |
| Loss (train) | EQLv2Softmax (γ=12.0, μ=0.8) |
| Loss (val/test) | CrossEntropyLoss |
| Early stopping patience | 30 epochs |
| Device | Auto-detected (CUDA / MPS / CPU) |
| Random seed | 42 (fully reproducible) |

Each fold trains until early stopping triggers based on validation loss. The best checkpoint per fold (lowest val loss) is saved and used for testing.

---

## Results

Averaged across all 10 folds on the held-out test split of each fold.

### Per-Class Metrics

| Class | DR (%) | FPR (%) | Precision (%) | F1-Score (%) |
|-------|--------|---------|---------------|--------------|
| DOS | 99.88 | 0.11 | 99.80 | 99.84 |
| Normal | 99.31 | 0.72 | 99.34 | 99.32 |
| Probe | 99.21 | 0.10 | 99.05 | 99.13 |
| R2L | 90.50 | 0.23 | 90.99 | 90.70 |
| U2R | 76.94 | 0.02 | 85.46 | 80.68 |

### Summary

| Metric | Macro Avg | Weighted Avg |
|--------|-----------|--------------|
| Accuracy (%) | 99.70 | 99.57 |
| Detection Rate (%) | 93.17 | 99.24 |
| FPR (%) | 0.24 | 0.43 |
| Precision (%) | 94.93 | 99.24 |
| F1-Score (%) | 93.94 | 99.24 |

| Overall Accuracy | MCC |
|------------------|-----|
| **99.24%** | **0.9872** |

> **Note on MCC:** Matthews Correlation Coefficient is reported alongside accuracy as a more reliable metric for imbalanced datasets. An MCC of 0.9872 (max = 1.0) indicates strong, well-balanced predictive performance across all five classes.

---

## Limitations

R2L and U2R show lower detection rates (90.5% and 76.9% respectively) compared to the other three classes. This is a well-documented challenge with NSL-KDD — both classes are severely underrepresented in the training data (995 and 52 samples), making generalization difficult even with EQLv2 loss. This is consistent with findings in the broader NSL-KDD literature and is an inherent property of the dataset rather than a model failure.

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/SyedZakariaRizvi/network-intrusion-detection.git
cd network-intrusion-detection
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Download the NSL-KDD dataset and place the files as follows:

```
network-intrusion-detection/
├── datasets/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── notebook/
│   └── hybridcnnattention.ipynb
...
```

Then update these two lines in the notebook to match your local paths:

```python
training_data = pd.read_csv("../datasets/KDDTrain+.txt")
testing_data = pd.read_csv("../datasets/KDDTest+.txt")
```

**4. Run the notebook**
```bash
jupyter notebook notebook/hybridcnnattention.ipynb
```

The notebook will auto-detect and use CUDA, MPS (Apple Silicon), or CPU.

---

## Requirements

```
torch
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
```

Install all at once:
```bash
pip install -r requirements.txt
```