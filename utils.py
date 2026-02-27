import numpy as np
import matplotlib.pyplot as plt


def dice_score(pred, mask):
    pred = pred > 0.5
    intersection = np.sum(pred * mask)
    return (2 * intersection) / (np.sum(pred) + np.sum(mask) + 1e-8)


def tumor_volume(mask, voxel_size=(1,1,1)):
    return np.sum(mask > 0.5) * np.prod(voxel_size)


def tumor_volume_ml(mask):
    return tumor_volume(mask) / 1000


def risk_score(volume_ml):
    if volume_ml > 2.5:
        return "High Risk"
    elif volume_ml > 1.0:
        return "Intermediate Risk"
    else:
        return "Low Risk"


def show_overlay(img, pred, mask, slice_num):
    plt.figure(figsize=(6,6))
    plt.imshow(img[:,:,slice_num], cmap='gray')
    plt.contour(mask[:,:,slice_num], colors='yellow')
    plt.contour(pred[:,:,slice_num] > 0.5, colors='red')
    plt.title("Yellow = GT, Red = Prediction")
    plt.show()