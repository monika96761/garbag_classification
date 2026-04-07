# 🗑️ Garbage Classification using AlexNet

A deep learning project that classifies garbage images into 6 waste categories using a pretrained AlexNet CNN, with visual explainability via GradCAM. Built with PyTorch and deployed as an interactive Streamlit web app.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c?style=flat&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-ff4b4b?style=flat&logo=streamlit)
![Accuracy](https://img.shields.io/badge/Val%20Accuracy-90.44%25-brightgreen?style=flat)

---

## 📌 Project Overview

| Field | Details |
|---|---|
| **Project Title** | Garbage Classification |
| **Application Area** | Computer Vision |
| **Algorithm** | CNN — AlexNet (pretrained, full fine-tune) |
| **Dataset** | TrashNet |
| **Dev Specifications** | Image preprocessing, data augmentation, predicted waste type with confidence score |

---

## 🎯 Results

| Metric | Value |
|---|---|
| Validation Accuracy | **90.44%** |
| Test Accuracy | **82.10%** |
| Best Epoch | 56 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Cardboard | 0.902 | 0.902 | 0.902 |
| Paper | 0.841 | 0.883 | 0.862 |
| Plastic | 0.808 | 0.857 | 0.832 |
| Metal | 0.778 | 0.854 | 0.814 |
| Glass | 0.829 | 0.667 | 0.739 |
| Trash | 0.667 | 0.667 | 0.667 |

> **Note:** The `trash` class has the lowest performance due to limited training samples (137 total images) in TrashNet — a known dataset imbalance issue.

---

## 🏗️ Project Structure

```
garbage_classification/
├── models/
│   └── alexnet.py          # AlexNet model definition
├── utils/
│   ├── transforms.py       # Image preprocessing & augmentation pipeline
│   ├── gradcam.py          # GradCAM visual explainability
│   └── inference.py        # Inference utilities
├── data/                   # Dataset (not included — see setup)
│   ├── train/
│   ├── val/
│   └── test/
├── results/                # Training outputs (not included)
│   ├── best_model.pth
│   ├── training_curves.png
│   └── confusion_matrix.png
├── app.py                  # Streamlit web app
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── prepare_dataset.py      # Dataset preparation script
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 🧠 Model Architecture

**AlexNet** (pretrained on ImageNet, fully fine-tuned on TrashNet)

- 5 Convolutional layers with ReLU activations and max pooling
- 3 Fully connected layers with dropout regularization
- Softmax output over 6 waste categories
- Input size: 227×227 RGB images

### Key Training Techniques

| Technique | Details |
|---|---|
| Pretrained weights | ImageNet pretrained AlexNet |
| Optimizer | AdamW |
| Learning rate | 1e-4 with Cosine Annealing |
| Loss function | CrossEntropyLoss with label smoothing (0.05) |
| Class imbalance | Weighted random sampler |
| Augmentation | Random crop, flip, rotation, color jitter, erasing |
| Early stopping | Patience = 20 epochs |

---

## 📦 Dataset

This project uses the **TrashNet** dataset.

- **Classes:** cardboard, glass, metal, paper, plastic, trash
- **Total images:** ~2,527
- **Split:** 80% train / 10% val / 10% test
- **Source:** [Kaggle — TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet)

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10+
- NVIDIA GPU recommended (tested on RTX 4060 Laptop)
- Git

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/garbage-classification.git
cd garbage-classification
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
# With NVIDIA GPU (recommended)
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
python -m pip install -r requirements.txt
```

### 4. Download the dataset
- Go to [TrashNet on Kaggle](https://www.kaggle.com/datasets/feyzazkefe/trashnet)
- Download and extract the zip file
- Place the 6 class folders inside `data/raw/`:

```
data/raw/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

### 5. Prepare dataset
```bash
python prepare_dataset.py
```

### 6. Train the model
```bash
python train.py
```

### 7. Evaluate on test set
```bash
python evaluate.py
```

### 8. Launch the web app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 🖥️ Web App Features

- **Image upload** — Upload any garbage image
- **Waste type prediction** — Predicts one of 6 classes
- **Confidence scores** — Per-class probability displayed as progress bars
- **GradCAM heatmap** — Visual explanation of where the model looked
- **Augmentation preview** — Shows what augmentations were applied during training

---

## 📊 Training Curves

Training and validation loss/accuracy curves are saved to `results/training_curves.png` after training.

---

## 🔍 GradCAM Explainability

GradCAM (Gradient-weighted Class Activation Mapping) highlights which regions of the input image influenced the model's prediction. This makes the model's decisions interpretable and transparent.

---

## 🗂️ .gitignore

Make sure your `.gitignore` includes:

```
venv/
__pycache__/
*.pyc
*.pth
data/
results/
*.zip
.env
```

---

## 📝 Acknowledgements

- Dataset: [TrashNet by Gary Thung and Mindy Yang](https://github.com/garythung/trashnet)
- Architecture: [AlexNet — Krizhevsky et al., 2012](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- Explainability: [GradCAM — Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)

