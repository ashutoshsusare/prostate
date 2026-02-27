import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(),
            nn.Conv3d(out_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    def __init__(self):
        super().__init__()

        self.e1 = DoubleConv(1, 32)
        self.e2 = DoubleConv(32, 64)
        self.e3 = DoubleConv(64, 128)

        self.pool = nn.MaxPool3d(2)

        self.b = DoubleConv(128, 256)

        self.u3 = nn.ConvTranspose3d(256, 128, 2, stride=2)
        self.d3 = DoubleConv(256, 128)

        self.u2 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.d2 = DoubleConv(128, 64)

        self.u1 = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.d1 = DoubleConv(64, 32)

        self.out = nn.Conv3d(32, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))

        b = self.b(self.pool(e3))

        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))

        return torch.sigmoid(self.out(d1))