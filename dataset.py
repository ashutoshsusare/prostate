import os
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
from scipy.ndimage import zoom


class LesionDataset3D(Dataset):
    def __init__(self, image_dir, mask_dir, target_shape=(128,128,64)):
        self.image_paths = sorted([
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.endswith(".nii") or f.endswith(".nii.gz")
        ])

        self.mask_paths = sorted([
            os.path.join(mask_dir, f)
            for f in os.listdir(mask_dir)
            if f.endswith(".nii") or f.endswith(".nii.gz")
        ])

        self.target_shape = target_shape

    def load(self, path):
        return nib.load(path).get_fdata().astype(np.float32)

    def resize(self, vol):
        factors = (
            self.target_shape[0]/vol.shape[0],
            self.target_shape[1]/vol.shape[1],
            self.target_shape[2]/vol.shape[2]
        )
        return zoom(vol, factors, order=1)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = self.load(self.image_paths[idx])
        mask = self.load(self.mask_paths[idx])

        img = self.resize(img)
        mask = self.resize(mask)

        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        return (
            torch.tensor(img).unsqueeze(0).float(),
            torch.tensor(mask).unsqueeze(0).float()
        )