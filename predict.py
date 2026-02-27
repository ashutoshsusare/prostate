import torch
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom
from models.unet3d import UNet3D
from utils import dice_score, tumor_volume_ml, risk_score, show_overlay


device = torch.device("cpu")

model = UNet3D()
model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval()


def predict(path, target_shape=(128,128,64)):
    vol = nib.load(path).get_fdata().astype(np.float32)

    factors = (
        target_shape[0]/vol.shape[0],
        target_shape[1]/vol.shape[1],
        target_shape[2]/vol.shape[2]
    )

    vol_r = zoom(vol, factors, order=1)
    vol_r = (vol_r - vol_r.min()) / (vol_r.max() - vol_r.min() + 1e-8)

    inp = torch.tensor(vol_r).float().unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(inp).cpu().numpy()[0,0]

    return vol_r, pred


# Test example
test_img = "data/Images/T2/your_image.nii.gz"
test_mask = "data/Masks/T2/your_mask.nii.gz"

img, pred = predict(test_img)

mask_gt = nib.load(test_mask).get_fdata()
mask_gt = zoom(mask_gt, pred.shape/np.array(mask_gt.shape), order=0)

dice = dice_score(pred, mask_gt)
vol = tumor_volume_ml(pred)

print("Dice =", dice)
print("Tumor Volume (mL) =", vol)
print("Risk =", risk_score(vol))

best_slice = np.argmax(mask_gt.sum(axis=(0,1)))
show_overlay(img, pred, mask_gt, best_slice)