"""
Author: Ryan Kamp
Affiliation: Department of Computer Science, University of Cincinnati
Location: Cincinnati, OH, USA
GitHub: https://github.com/ryanjosephkamp
Course: CS6078 Generative AI
Assignment: Assignment 8 – AutoEncoder vs. UNet (Chapter 4 of Hands-on GenAI)
Date: February 10, 2026
models.py

This module contains all model architecture definitions for the comparative study:
- Standard AutoEncoder
- Variational AutoEncoder (VAE)
- UNet (with and without skip connections)
- UNet without skip connections, with a linear bottleneck (UNetNoSkipLatent, added November 2026)
"""

import torch
from torch import nn


# ==============================================================================
# Helper Functions
# ==============================================================================

def conv_block(in_channels, out_channels, kernel_size=4, stride=2, padding=1):
    """Standard convolutional block with BatchNorm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


def conv_transpose_block(
    in_channels,
    out_channels,
    kernel_size=3,
    stride=2,
    padding=1,
    output_padding=0,
    with_act=True,
):
    """Transposed convolutional block for upsampling."""
    modules = [
        nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
        ),
    ]
    if with_act:
        modules.append(nn.BatchNorm2d(out_channels))
        modules.append(nn.ReLU())
    return nn.Sequential(*modules)


# ==============================================================================
# Standard AutoEncoder
# ==============================================================================

class Encoder(nn.Module):
    """Encoder for Standard AutoEncoder."""
    
    def __init__(self, in_channels, latent_dims):
        super().__init__()
        self.conv_layers = nn.Sequential(
            conv_block(in_channels, 128),
            conv_block(128, 256),
            conv_block(256, 512),
            conv_block(512, 1024),
        )
        # After 4 conv blocks with stride=2: 32->16->8->4->2
        # Output: 1024 channels * 2 * 2 = 4096 features
        self.linear = nn.Linear(1024 * 2 * 2, latent_dims)

    def forward(self, x):
        bs = x.shape[0]
        x = self.conv_layers(x)
        x = self.linear(x.reshape(bs, -1))
        return x


class Decoder(nn.Module):
    """Decoder for Standard AutoEncoder and VAE."""
    
    def __init__(self, out_channels, latent_dims):
        super().__init__()
        self.linear = nn.Linear(latent_dims, 1024 * 4 * 4)
        # 3 transpose convs: 4→8→16→32 (all need output_padding=1)
        self.t_conv_layers = nn.Sequential(
            conv_transpose_block(1024, 512, output_padding=1),
            conv_transpose_block(512, 256, output_padding=1),
            conv_transpose_block(256, out_channels, output_padding=1, with_act=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        bs = x.shape[0]
        x = self.linear(x)
        x = x.reshape((bs, 1024, 4, 4))
        x = self.t_conv_layers(x)
        x = self.sigmoid(x)
        return x


class AutoEncoder(nn.Module):
    """
    Standard AutoEncoder for image reconstruction.
    
    Architecture:
    - Encoder: 4 convolutional blocks (128→256→512→1024) + linear layer
    - Decoder: Linear layer + 3 transposed conv blocks + sigmoid
    
    Loss: MSE reconstruction loss
    """
    
    def __init__(self, in_channels=1, latent_dims=2):
        super().__init__()
        self.encoder = Encoder(in_channels, latent_dims)
        self.decoder = Decoder(in_channels, latent_dims)
        self.latent_dims = latent_dims
        self.model_name = "AutoEncoder"

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x):
        return self.decode(self.encode(x))
    
    def get_latent(self, x):
        """Get latent representation for visualization."""
        return self.encode(x)


# ==============================================================================
# Variational AutoEncoder (VAE)
# ==============================================================================

class VAEEncoder(nn.Module):
    """Encoder for VAE that outputs mean and log-variance."""
    
    def __init__(self, in_channels, latent_dims):
        super().__init__()
        self.conv_layers = nn.Sequential(
            conv_block(in_channels, 128),
            conv_block(128, 256),
            conv_block(256, 512),
            conv_block(512, 1024),
        )
        # After 4 conv blocks with stride=2: 32->16->8->4->2
        # Output: 1024 channels * 2 * 2 = 4096 features
        # Fully connected layers for mean and log-variance
        self.mu = nn.Linear(1024 * 2 * 2, latent_dims)
        self.logvar = nn.Linear(1024 * 2 * 2, latent_dims)

    def forward(self, x):
        bs = x.shape[0]
        x = self.conv_layers(x)
        x = x.reshape(bs, -1)
        mu = self.mu(x)
        logvar = self.logvar(x)
        return (mu, logvar)


class VAE(nn.Module):
    """
    Variational AutoEncoder with reparameterization trick.
    
    Architecture:
    - Encoder: 4 conv blocks → linear layers for μ and log(σ²)
    - Decoder: Same as standard AutoEncoder
    
    Loss: squared error summed over pixels + KL divergence
    """
    
    def __init__(self, in_channels=1, latent_dims=2):
        super().__init__()
        self.encoder = VAEEncoder(in_channels, latent_dims)
        self.decoder = Decoder(in_channels, latent_dims)
        self.latent_dims = latent_dims
        self.model_name = "VAE"

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        # Obtain parameters of the normal (Gaussian) distribution
        mu, logvar = self.encode(x)
        
        # Sample from the distribution using reparameterization trick
        std = torch.exp(0.5 * logvar)
        z = self.sample(mu, std)
        
        # Decode the latent point to pixel space
        reconstructed = self.decode(z)
        
        return reconstructed, mu, logvar

    def sample(self, mu, std):
        """Reparameterization trick: sample from N(0, I), translate and scale."""
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def get_latent(self, x):
        """Get latent representation (mean) for visualization."""
        mu, _ = self.encode(x)
        return mu


# ==============================================================================
# UNet Architectures
# ==============================================================================

class BasicUNet(nn.Module):
    """
    Basic UNet with skip connections (original architecture from GA8D.py).
    
    Architecture:
    - 3 down layers; the outputs of the first two are stored for skip connections
    - 3 up layers; the second and third add a stored output (additive skips)
    - Used for denoising (predicts clean image from noisy input)
    """
    
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.down_layers = nn.ModuleList([
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
        ])
        self.up_layers = nn.ModuleList([
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.Conv2d(64, 32, kernel_size=5, padding=2),
            nn.Conv2d(32, out_channels, kernel_size=5, padding=2),
        ])
        self.act = nn.SiLU()
        self.downscale = nn.MaxPool2d(2)
        self.upscale = nn.Upsample(scale_factor=2)
        self.model_name = "UNet_WithSkip"

    def forward(self, x):
        h = []
        for i, l in enumerate(self.down_layers):
            x = self.act(l(x))
            if i < 2:  # For all but the third (final) down layer
                h.append(x)  # Store output for skip connection
                x = self.downscale(x)

        for i, l in enumerate(self.up_layers):
            if i > 0:  # For all except the first up layer
                x = self.upscale(x)
                x += h.pop()  # Add skip connection
            x = self.act(l(x))

        return x


class BasicUNetNoSkip(nn.Module):
    """
    Basic UNet WITHOUT skip connections (modified for assignment).
    
    This is the modified architecture required by the assignment:
    "Modify the UNet model in GA8D.py to remove the skip connections."
    
    Architecture:
    - 3 down layers (NO skip connections stored)
    - 3 up layers (NO skip connections added)
    - Used for denoising (predicts clean image from noisy input)
    
    Key difference from BasicUNet:
    - Removed: h.append(x) in down path
    - Removed: x += h.pop() in up path
    """
    
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.down_layers = nn.ModuleList([
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
        ])
        self.up_layers = nn.ModuleList([
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.Conv2d(64, 32, kernel_size=5, padding=2),
            nn.Conv2d(32, out_channels, kernel_size=5, padding=2),
        ])
        self.act = nn.SiLU()
        self.downscale = nn.MaxPool2d(2)
        self.upscale = nn.Upsample(scale_factor=2)
        self.model_name = "UNet_NoSkip"
        self.latent_dims = None  # UNet doesn't have explicit latent space

    def forward(self, x):
        # Downward path - NO skip connections stored
        for i, l in enumerate(self.down_layers):
            x = self.act(l(x))
            if i < 2:  # For all but the third (final) down layer
                # REMOVED: h.append(x) - No skip connection storage
                x = self.downscale(x)

        # Upward path - NO skip connections added
        for i, l in enumerate(self.up_layers):
            if i > 0:  # For all except the first up layer
                x = self.upscale(x)
                # REMOVED: x += h.pop() - No skip connection addition
            x = self.act(l(x))

        return x


class UNetNoSkipLatent(BasicUNetNoSkip):
    """
    BasicUNetNoSkip with a linear bottleneck between the down and up paths.

    The 64 x 8 x 8 output of the down path (for a 32 x 32 input) is flattened,
    mapped to `latent_dims` values, and mapped back to 64 x 8 x 8 before the up
    path, so everything the up path sees passes through `latent_dims` numbers.
    With latent_dims=2 the narrowest layer matches the autoencoder's latent size.

    The convolution layers are created first, in the same order as in
    BasicUNetNoSkip, so under the same seed they start from the same weights.
    """

    def __init__(self, in_channels=1, out_channels=1, latent_dims=2):
        super().__init__(in_channels=in_channels, out_channels=out_channels)
        self.to_latent = nn.Linear(64 * 8 * 8, latent_dims)
        self.from_latent = nn.Linear(latent_dims, 64 * 8 * 8)
        self.model_name = f"UNet_NoSkip_Latent{latent_dims}"
        self.latent_dims = latent_dims

    def encode(self, x):
        """Down path, then the linear map to `latent_dims` values."""
        for i, l in enumerate(self.down_layers):
            x = self.act(l(x))
            if i < 2:
                x = self.downscale(x)
        return self.to_latent(x.flatten(1))

    def decode(self, z):
        """Linear map back to 64 x 8 x 8, then the up path."""
        x = self.from_latent(z).reshape(z.shape[0], 64, 8, 8)
        for i, l in enumerate(self.up_layers):
            if i > 0:
                x = self.upscale(x)
            x = self.act(l(x))
        return x

    def forward(self, x):
        return self.decode(self.encode(x))


# ==============================================================================
# Model Factory Function
# ==============================================================================

def get_model(model_type, in_channels=1, latent_dims=2, device='cpu'):
    """
    Factory function to create models.
    
    Args:
        model_type: One of 'autoencoder', 'vae', 'unet', 'unet_skip'
        in_channels: Number of input channels (1 for grayscale)
        latent_dims: Dimension of latent space (for AE and VAE)
        device: 'cpu' or 'cuda'
    
    Returns:
        Instantiated model on specified device
    """
    model_type = model_type.lower()
    
    if model_type == 'autoencoder':
        model = AutoEncoder(in_channels=in_channels, latent_dims=latent_dims)
    elif model_type == 'vae':
        model = VAE(in_channels=in_channels, latent_dims=latent_dims)
    elif model_type == 'unet' or model_type == 'unet_noskip':
        model = BasicUNetNoSkip(in_channels=in_channels, out_channels=in_channels)
    elif model_type == 'unet_skip':
        model = BasicUNet(in_channels=in_channels, out_channels=in_channels)
    else:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Choose from: autoencoder, vae, unet, unet_skip")
    
    return model.to(device)


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model):
    """Get a dictionary of model information."""
    return {
        'name': getattr(model, 'model_name', model.__class__.__name__),
        'parameters': count_parameters(model),
        'latent_dims': getattr(model, 'latent_dims', None),
    }


# ==============================================================================
# Loss Functions
# ==============================================================================

def reconstruction_loss(pred, target):
    """Standard MSE reconstruction loss."""
    return torch.nn.functional.mse_loss(pred, target, reduction='mean')


def vae_loss(batch, reconstructed, mu, logvar):
    """
    VAE loss combining reconstruction and KL divergence.
    
    Args:
        batch: Original input images
        reconstructed: Reconstructed images from VAE
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
    
    Returns:
        Combined loss value
    """
    bs = batch.shape[0]
    
    # Reconstruction loss from the pixels - sum per image
    reconstruction_loss = torch.nn.functional.mse_loss(
        reconstructed.reshape(bs, -1),
        batch.reshape(bs, -1),
        reduction='none',
    ).sum(dim=-1)
    
    # KL-divergence loss, per input image
    # KL(N(mu, sigma) || N(0, 1)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
    
    # Combine both losses and get the mean across images
    loss = (reconstruction_loss + kl_loss).mean(dim=0)
    
    return loss


def corrupt(x, noise, amount):
    """
    Corrupt images by blending with noise.
    Used for UNet denoising training.
    
    Args:
        x: Clean images
        noise: Random noise of same shape
        amount: Noise amount (0 = clean, 1 = pure noise)
    
    Returns:
        Corrupted images
    """
    amount = amount.view(-1, 1, 1, 1)  # Make broadcastable
    return x * (1 - amount) + noise * amount


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test each model
    for model_type in ['autoencoder', 'vae', 'unet']:
        model = get_model(model_type, device=device)
        info = get_model_info(model)
        print(f"\n{info['name']}:")
        print(f"  Parameters: {info['parameters']:,}")
        print(f"  Latent dims: {info['latent_dims']}")
        
        # Test forward pass
        x = torch.randn(4, 1, 32, 32).to(device)
        if model_type == 'vae':
            out, mu, logvar = model(x)
            print(f"  Output shape: {out.shape}")
            print(f"  Mu shape: {mu.shape}")
        else:
            out = model(x)
            print(f"  Output shape: {out.shape}")
    
    print("\nAll models created and tested successfully!")
