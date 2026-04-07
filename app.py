"""
app.py
Garbage Classification — Streamlit Web App

Run with:
    streamlit run app.py

Features:
  - Upload any garbage image
  - AlexNet predicts waste type with confidence scores (bar per class)
  - GradCAM heatmap shows which region the model focused on
  - Augmentation preview panel (sidebar)
  - Model info + metrics panel
"""

from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Garbage Classifier",
    page_icon="♻️",
    layout="wide",
)

# ── Paths ────────────────────────────────────────────────────────────────────
CHECKPOINT   = Path("./results/best_model.pth")
CONFUSION_IMG = Path("./results/confusion_matrix.png")
TRAINING_IMG  = Path("./results/training_curves.png")
EVAL_REPORT   = Path("./results/evaluation_report.txt")

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Cached model load ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model_cached():
    if not CHECKPOINT.exists():
        return None
    from utils.inference import load_model
    return load_model(CHECKPOINT, DEVICE)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("♻️ Garbage Classifier")
    st.caption("AlexNet · TrashNet · GradCAM")
    st.divider()

    # ── Model info ────────────────────────────────────────────────────────────
    st.subheader("Model Info")
    info_cols = st.columns(2)
    info_cols[0].metric("Architecture", "AlexNet")
    info_cols[1].metric("Dataset",      "TrashNet")
    info_cols[0].metric("Classes",      str(len(CLASSES)))
    info_cols[1].metric("Device",       str(DEVICE).upper())

    if CHECKPOINT.exists():
        ckpt = torch.load(CHECKPOINT, map_location="cpu")
        st.metric("Best Val Acc", f"{ckpt['val_acc']*100:.1f}%")
        st.metric("Trained Epochs", str(ckpt["epoch"]))

    st.divider()

    # ── Augmentation info ────────────────────────────────────────────────────
    st.subheader("Data Augmentation Used")
    augmentations = [
        ("RandomResizedCrop", "227×227, scale 0.7–1.0"),
        ("RandomHorizontalFlip", "p = 0.5"),
        ("RandomVerticalFlip", "p = 0.1"),
        ("RandomRotation", "±15°"),
        ("ColorJitter", "brightness, contrast, saturation"),
        ("Normalize", "ImageNet mean & std"),
    ]
    for name, detail in augmentations:
        st.markdown(f"**{name}**  \n`{detail}`")

    st.divider()

    # ── Classes ───────────────────────────────────────────────────────────────
    st.subheader("Classes")
    for cls in CLASSES:
        st.write(f"• {cls.capitalize()}")


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("Garbage Classification")
st.markdown(
    "Upload an image of garbage and the AlexNet model will predict its waste type, "
    "show confidence scores, and highlight the region it focused on using **GradCAM**."
)

model = load_model_cached()
if model is None:
    st.error(
        "No trained model found at `./results/best_model.pth`.  \n"
        "Run `python train.py` first, then `python evaluate.py`, then launch this app."
    )
    st.stop()

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a garbage image (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is None:
    st.info("Upload an image above to get started.")

    # Show sample instructions
    with st.expander("What kinds of images work best?"):
        st.markdown("""
- **Cardboard**: boxes, tubes, brown paper packaging  
- **Glass**: bottles, jars, drinking glasses  
- **Metal**: cans, foil, tin containers  
- **Paper**: newspaper, office paper, magazines  
- **Plastic**: bottles, bags, containers  
- **Trash**: food waste, mixed unrecyclable waste  

Take a photo with good lighting and a clear background for best results.
        """)
    st.stop()


# ── Inference ─────────────────────────────────────────────────────────────────
pil_image = Image.open(uploaded).convert("RGB")

from utils.inference import preprocess_image, predict, BIN_INFO
from utils.gradcam   import get_gradcam_overlay
from utils.transforms import augmentation_preview_transforms, AUGMENTATION_DESCRIPTIONS

tensor, img_np = preprocess_image(pil_image)

with st.spinner("Classifying..."):
    predicted_class, confidence, scores = predict(model, tensor, DEVICE)

bin_data = BIN_INFO[predicted_class]

# ── Result header ─────────────────────────────────────────────────────────────
st.divider()
result_col, bin_col = st.columns([2, 1])

with result_col:
    colour = bin_data["colour"]
    st.markdown(
        f"<h2 style='color:{colour}; margin:0'>▸ {predicted_class.upper()}</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(f"**Confidence:** {confidence*100:.1f}%")

with bin_col:
    st.markdown(
        f"<div style='background:{colour}22; border-left:4px solid {colour}; "
        f"padding:12px 16px; border-radius:8px;'>"
        f"<b>🗑 {bin_data['bin']}</b><br>"
        f"<small>{bin_data['tip']}</small>"
        f"</div>",
        unsafe_allow_html=True,
    )

st.divider()

# ── Confidence scores per class ───────────────────────────────────────────────
st.subheader("Confidence Scores — All Classes")
sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
for cls_name, prob in sorted_scores:
    col1, col2 = st.columns([1, 5])
    col1.markdown(f"**{cls_name}**")
    col2.progress(
        float(prob),
        text=f"{prob*100:.1f}%",
    )

st.divider()

# ── Images: original + GradCAM ────────────────────────────────────────────────
st.subheader("GradCAM — Where Did the Model Look?")
st.caption(
    "GradCAM highlights the regions of the image that most influenced the model's prediction. "
    "Warmer colours (red/orange) = higher importance."
)

with st.spinner("Generating GradCAM heatmap..."):
    overlay = get_gradcam_overlay(
        model=model,
        input_tensor=tensor,
        original_image_np=img_np,
        target_class=CLASSES.index(predicted_class),
        device=DEVICE,
    )

img_col, cam_col = st.columns(2)
with img_col:
    st.image(pil_image, caption="Original Image", use_container_width=True)
with cam_col:
    st.image(overlay, caption=f"GradCAM Heatmap → {predicted_class}", use_container_width=True)

st.divider()

# ── Augmentation preview ──────────────────────────────────────────────────────
st.subheader("Augmentation Preview")
st.caption(
    "These are sample augmented versions of your uploaded image — "
    "exactly what the model saw during training."
)

aug_cols = st.columns(4)
for i, (col, desc) in enumerate(zip(aug_cols, AUGMENTATION_DESCRIPTIONS)):
    aug_img = augmentation_preview_transforms(pil_image)
    col.image(aug_img, caption=desc, use_container_width=True)

st.divider()

# ── Model metrics ─────────────────────────────────────────────────────────────
st.subheader("Model Metrics")
metrics_tab, report_tab, train_tab = st.tabs(
    ["Confusion Matrix", "Classification Report", "Training Curves"]
)

with metrics_tab:
    if CONFUSION_IMG.exists():
        st.image(str(CONFUSION_IMG), use_container_width=True)
    else:
        st.info("Run `python evaluate.py` to generate the confusion matrix.")

with report_tab:
    if EVAL_REPORT.exists():
        st.code(EVAL_REPORT.read_text(), language="text")
    else:
        st.info("Run `python evaluate.py` to generate the evaluation report.")

with train_tab:
    if TRAINING_IMG.exists():
        st.image(str(TRAINING_IMG), use_container_width=True)
    else:
        st.info("Training curves will appear here after `python train.py`.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Garbage Classification · AlexNet (CNN) · TrashNet Dataset · "
    "Image Preprocessing + Data Augmentation · GradCAM Explainability"
)