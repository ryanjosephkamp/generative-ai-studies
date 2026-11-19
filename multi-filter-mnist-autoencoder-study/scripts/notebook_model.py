"""The seven-filter comparison's autoencoder, as defined in cell 8 of
colab_notebooks/kamp_hw5_filter_comparison_colab.ipynb (2,135,569 parameters at latent size 16).

The layers and their names match the notebook, so the state dicts it saved load directly.
"""
import torch.nn as nn


class Encoder(nn.Module):
    """Four 3 x 3 conv blocks with BatchNorm, ReLU, and max pooling (28 -> 14 -> 7 -> 3 -> 1),
    then a linear layer to the latent vector."""

    def __init__(self, in_channels: int = 1, latent_dims: int = 16):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                          nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2)),
            nn.Sequential(nn.Conv2d(32, 64, kernel_size=3, padding=1),
                          nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2)),
            nn.Sequential(nn.Conv2d(64, 128, kernel_size=3, padding=1),
                          nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2)),
            nn.Sequential(nn.Conv2d(128, 256, kernel_size=3, padding=1),
                          nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.MaxPool2d(3, 3)),
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(256, latent_dims)

    def forward(self, x):
        return self.fc(self.flatten(self.conv_layers(x)))


class Decoder(nn.Module):
    """A linear layer to 256 x 1 x 1, then transposed convs (1 -> 7 -> 14 -> 28) and a sigmoid."""

    def __init__(self, out_channels: int = 1, latent_dims: int = 16):
        super().__init__()
        self.fc = nn.Linear(latent_dims, 256)
        self.unflatten = nn.Unflatten(1, (256, 1, 1))
        self.deconv_layers = nn.Sequential(
            nn.Sequential(nn.ConvTranspose2d(256, 128, kernel_size=7, stride=1, padding=0),
                          nn.BatchNorm2d(128), nn.ReLU(inplace=True)),
            nn.Sequential(nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                          nn.BatchNorm2d(64), nn.ReLU(inplace=True)),
            nn.Sequential(nn.ConvTranspose2d(64, out_channels, kernel_size=4, stride=2, padding=1),
                          nn.Sigmoid()),
        )

    def forward(self, x):
        return self.deconv_layers(self.unflatten(self.fc(x)))


class AutoEncoder(nn.Module):
    """Encoder and decoder joined; maps a 1 x 28 x 28 image in [0, 1] to one in [0, 1]."""

    def __init__(self, in_channels: int = 1, latent_dims: int = 16):
        super().__init__()
        self.encoder = Encoder(in_channels, latent_dims)
        self.decoder = Decoder(in_channels, latent_dims)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))
