import torch
from torch.utils.data import DataLoader
from dataset import LesionDataset3D
from models.unet3d import UNet3D
from tqdm import tqdm
import os


device = torch.device("cpu")

image_dir = "data/Images/T2"
mask_dir = "data/Masks/T2"

dataset = LesionDataset3D(image_dir, mask_dir)
loader = DataLoader(dataset, batch_size=1, shuffle=True)


class DiceLoss(torch.nn.Module):
    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        return 1 - (2. * intersection) / (pred.sum() + target.sum() + 1e-8)


model = UNet3D().to(device)
loss_fn = DiceLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 2

for ep in range(epochs):
    total = 0
    for img, mask in tqdm(loader):
        img, mask = img.to(device), mask.to(device)

        pred = model(img)
        loss = loss_fn(pred, mask)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()

    print(f"Epoch {ep+1}/{epochs} Loss = {total/len(loader):.4f}")

torch.save(model.state_dict(), "model.pth")
print("Model saved as model.pth")