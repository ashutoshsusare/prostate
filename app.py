import streamlit as st
import torch
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
import tempfile
import os

from models.unet3d import UNet3D
from utils import tumor_volume_ml, risk_score


# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Prostate MRI Analysis", layout="wide")

device = torch.device("cpu")
MODEL_PATH = "model.pth"


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = UNet3D()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


model = load_model()


# ---------------- TITLE ----------------
st.title("🧠 AI Prostate MRI Analysis System")
st.markdown("Upload 3D Prostate MRI (.nii / .nii.gz)")


# ---------------- FILE UPLOADER ----------------
uploaded_file = st.file_uploader(
    "Drag and drop file here",
    type=["nii", "nii.gz"]
)


if uploaded_file is not None:

    st.info("Running AI analysis...")

    # -------- SAVE TEMP FILE --------
    suffix = ".nii.gz" if uploaded_file.name.endswith(".gz") else ".nii"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # -------- LOAD MRI --------
    img = nib.load(tmp_path).get_fdata().astype(np.float32)

    # Remove temp file
    os.remove(tmp_path)

    # -------- RESIZE --------
    target_shape = (128, 128, 64)

    factors = (
        target_shape[0] / img.shape[0],
        target_shape[1] / img.shape[1],
        target_shape[2] / img.shape[2],
    )

    img_resized = zoom(img, factors, order=1)

    # Normalize
    img_resized = (img_resized - img_resized.min()) / (
        img_resized.max() - img_resized.min() + 1e-8
    )

    # -------- MODEL PREDICTION --------
    input_tensor = (
        torch.tensor(img_resized)
        .unsqueeze(0)
        .unsqueeze(0)
        .float()
        .to(device)
    )

    with torch.no_grad():
        pred = model(input_tensor).cpu().numpy()[0, 0]

    # -------- AUTO SELECT BEST SLICE --------
    lesion_area = pred.sum(axis=(0, 1))
    best_slice = np.argmax(lesion_area)

    raw_slice = img_resized[:, :, best_slice]
    pred_slice = pred[:, :, best_slice] > 0.5

    # -------- DISPLAY IMAGES --------
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Uploaded MRI")
        fig1, ax1 = plt.subplots()
        ax1.imshow(raw_slice, cmap="gray")
        ax1.axis("off")
        st.pyplot(fig1)

    with col2:
        st.subheader("AI Detected Lesion")
        fig2, ax2 = plt.subplots()
        ax2.imshow(raw_slice, cmap="gray")
        ax2.contour(pred_slice, colors="red", linewidths=2)
        ax2.axis("off")
        st.pyplot(fig2)

    # -------- CLINICAL REPORT --------
    st.markdown("---")
    st.header("AI Clinical Report")

    volume_ml = tumor_volume_ml(pred)
    risk = risk_score(volume_ml)
    confidence = float(np.mean(pred)) * 100

    c1, c2 = st.columns(2)

    with c1:
        st.metric("Lesion Volume (mL)", f"{volume_ml:.2f}")
        st.metric("Detection Confidence", f"{confidence:.1f}%")

    with c2:
        st.metric("Risk Grade", risk)
        st.metric("Recommended Margin", "8 mm")

    st.success("AI Diagnosis Completed Successfully")