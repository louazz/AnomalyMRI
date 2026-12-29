"""AE, VAE and coarse-noise DAE built on the shared backbone.

Common interface:
  loss_and_logs(x, mask, generator=None) -> (loss, {name: float})  training objective
  reconstruct(x)                          -> x_hat                  deterministic, clean input
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Decoder, Encoder


def recon_loss(x_hat: torch.Tensor, x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "l1":
        return F.l1_loss(x_hat, x)
    if kind == "l2":
        return F.mse_loss(x_hat, x)
    raise ValueError(f"unknown recon loss {kind!r}")


class AE(nn.Module):
    """Plain convolutional autoencoder: no skip connections, spatial 16x16 bottleneck
    squeezed to `latent_channels` by a 1x1 conv (8 ch -> 2048 values for a 16384-px image)."""

    def __init__(self, channels=(32, 64, 128, 256), latent_channels: int = 8, loss: str = "l1"):
        super().__init__()
        self.encoder = Encoder(1, channels)
        self.to_latent = nn.Conv2d(channels[-1], latent_channels, 1)
        self.from_latent = nn.Conv2d(latent_channels, channels[-1], 1)
        self.decoder = Decoder(1, channels, skip=False)
        self.loss_kind = loss

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        z = self.to_latent(self.encoder(x)[-1])
        return self.decoder(self.from_latent(z))

    def loss_and_logs(self, x, mask, generator=None):
        rec = recon_loss(self.reconstruct(x), x, self.loss_kind)
        return rec, {"recon": rec.item()}


class VAE(nn.Module):
    """Same encoder/decoder as the AE with a Gaussian spatial latent (16x16 x latent_channels).
    loss = recon (mean per pixel) + beta * KL (mean per latent element)."""

    def __init__(self, channels=(32, 64, 128, 256), latent_channels: int = 8, loss: str = "l1", beta: float = 1e-3):
        super().__init__()
        self.encoder = Encoder(1, channels)
        self.to_stats = nn.Conv2d(channels[-1], 2 * latent_channels, 1)
        self.from_latent = nn.Conv2d(latent_channels, channels[-1], 1)
        self.decoder = Decoder(1, channels, skip=False)
        self.loss_kind, self.beta = loss, beta

    def encode(self, x):
        mu, logvar = self.to_stats(self.encoder(x)[-1]).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 10)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encode(x)  # posterior mean at test time
        return self.decoder(self.from_latent(mu))

    def loss_and_logs(self, x, mask, generator=None):
        mu, logvar = self.encode(x)
        eps = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
        z = mu + eps * torch.exp(0.5 * logvar)
        x_hat = self.decoder(self.from_latent(z))
        rec = recon_loss(x_hat, x, self.loss_kind)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).float().mean()
        loss = rec + self.beta * kl
        return loss, {"recon": rec.item(), "kl": kl.item()}


def coarse_noise(x: torch.Tensor, mask: torch.Tensor, res: int = 16, std: float = 0.2,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Kascenas et al. (MIDL 2022) coarse noise: N(0, std) at res x res, bilinearly upsampled
    to the image size, randomly rolled (so the coarse grid does not align with the anatomy),
    and applied only inside the brain mask."""
    b, c, h, w = x.shape
    n = torch.randn((b, c, res, res), device=x.device, generator=generator) * std
    n = F.interpolate(n, size=(h, w), mode="bilinear", align_corners=False)
    shifts = torch.randint(0, h, (2,), generator=generator, device=x.device).tolist() if generator is not None \
        else torch.randint(0, h, (2,)).tolist()
    n = torch.roll(n, shifts=shifts, dims=(-2, -1))
    return x + n * mask.to(x.dtype)


class DAE(nn.Module):
    """U-Net WITH skip connections trained to remove coarse noise; target = clean image."""

    def __init__(self, channels=(32, 64, 128, 256), loss: str = "l2", noise_res: int = 16, noise_std: float = 0.2):
        super().__init__()
        self.encoder = Encoder(1, channels)
        self.decoder = Decoder(1, channels, skip=True)
        self.loss_kind, self.noise_res, self.noise_std = loss, noise_res, noise_std

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        return self.decoder(feats[-1], feats)

    def loss_and_logs(self, x, mask, generator=None):
        x_noisy = coarse_noise(x, mask, self.noise_res, self.noise_std, generator)
        rec = recon_loss(self.reconstruct(x_noisy), x, self.loss_kind)
        return rec, {"recon": rec.item()}


def build_model(cfg: dict) -> nn.Module:
    kind = cfg["model"].lower()
    ch = tuple(cfg.get("channels", (32, 64, 128, 256)))
    if kind == "ae":
        return AE(ch, cfg.get("latent_channels", 8), cfg.get("loss", "l1"))
    if kind == "vae":
        return VAE(ch, cfg.get("latent_channels", 8), cfg.get("loss", "l1"), cfg.get("beta", 1e-3))
    if kind == "dae":
        return DAE(ch, cfg.get("loss", "l2"), cfg.get("noise_res", 16), cfg.get("noise_std", 0.2))
    raise ValueError(f"unknown model {kind!r}")
