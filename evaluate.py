import os
import torch
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from models.unet3d import UNet3D
from utils import dice_score, tumor_volume_ml, risk_score, show_overlay


# ---------------- DEVICE ----------------
device = torch.device("cpu")


# ---------------- LOAD MODEL ----------------
def load_model(model_path="model.pth"):
    model = UNet3D()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


# ---------------- CORE EVALUATION ----------------
def evaluate_case(image_path, mask_path, model, target_shape=(128,128,64)):
    """
    Evaluate model on a single case using image + mask path.
    """

    # -------- Load Image --------
    vol = nib.load(image_path).get_fdata().astype(np.float32)

    factors = (
        target_shape[0]/vol.shape[0],
        target_shape[1]/vol.shape[1],
        target_shape[2]/vol.shape[2]
    )

    vol_r = zoom(vol, factors, order=1)

    # Normalize
    vol_r = (vol_r - vol_r.min()) / (vol_r.max() - vol_r.min() + 1e-8)

    inp = torch.tensor(vol_r).float().unsqueeze(0).unsqueeze(0).to(device)

    # -------- Predict --------
    with torch.no_grad():
        pred = model(inp).cpu().numpy()[0,0]

    # -------- Load GT Mask --------
    mask_gt = nib.load(mask_path).get_fdata()
    mask_gt = zoom(mask_gt, pred.shape / np.array(mask_gt.shape), order=0)

    # -------- Metrics --------
    dice = dice_score(pred, mask_gt)
    vol_ml = tumor_volume_ml(pred)
    risk = risk_score(vol_ml)

    # -------- Best Slice --------
    lesion_sums = mask_gt.sum(axis=(0,1))
    best_slice = np.argmax(lesion_sums)

    print("\n---------------------------------")
    print(f"Evaluating: {os.path.basename(image_path)}")
    print("Dice Score:", round(dice, 4))
    print("Tumor Volume (mL):", round(vol_ml, 4))
    print("Risk Level:", risk)
    print("Best Lesion Slice:", best_slice)
    print("---------------------------------")

    show_overlay(vol_r, pred, mask_gt, best_slice)

    return dice, vol_ml, best_slice


# ---------------- HELPER: EVALUATE BY INDEX ----------------
def evaluate_by_index(i, model, image_dir, mask_dir):
    images = sorted(os.listdir(image_dir))
    masks = sorted(os.listdir(mask_dir))

    image_path = os.path.join(image_dir, images[i])
    mask_path = os.path.join(mask_dir, masks[i])

    return evaluate_case(image_path, mask_path, model)


# ---------------- HELPER: EVALUATE BY FILENAME ----------------
def evaluate_by_filename(filename, model, image_dir, mask_dir):
    images = sorted(os.listdir(image_dir))
    masks = sorted(os.listdir(mask_dir))

    img_file = [f for f in images if filename in f][0]
    mask_file = [f for f in masks if filename in f][0]

    image_path = os.path.join(image_dir, img_file)
    mask_path = os.path.join(mask_dir, mask_file)

    return evaluate_case(image_path, mask_path, model)


# ---------------- RUN EXAMPLE ----------------
if __name__ == "__main__":

    IMAGE_DIR = "data/Images/T2"
    MASK_DIR = "data/Masks/T2"

    model = load_model("model.pth")

    # Example 1: evaluate first case
    evaluate_by_index(0, model, IMAGE_DIR, MASK_DIR)

    # Example 2: evaluate by filename substring
    # evaluate_by_filename("patient_001", model, IMAGE_DIR, MASK_DIR)