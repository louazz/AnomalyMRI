"""Inference and anomaly maps: |x - x_hat| * brain mask, then a 5x5 median filter."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models import build_model

from .metrics import score_histograms


def load_model(ckpt_path: str | Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["cfg"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def median_filter2d(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Per-slice k x k median filter on (B,1,H,W) (zero padding; maps are 0 outside the brain)."""
    b, c, h, w = x.shape
    patches = F.unfold(x, kernel_size=k, padding=k // 2)            # (B, k*k, H*W)
    return patches.median(dim=1).values.view(b, c, h, w)


@torch.no_grad()
def reconstruct_and_score(model, img: torch.Tensor, brain: torch.Tensor, amp: bool = True,
                          median_k: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (x_hat, anomaly_map) for a batch. The DAE gets the CLEAN input here."""
    x = img.float()
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
        x_hat = model.reconstruct(x)
    x_hat = x_hat.float()
    residual = (x - x_hat).abs() * brain.float()
    amap = median_filter2d(residual, median_k) if median_k > 1 else residual
    return x_hat, amap


@torch.no_grad()
def subject_histograms(model, data, device, batch_size: int = 64, amp: bool = True, median_k: int = 5) -> dict:
    """Run the model over a SliceSet, re-stack slices into per-subject volumes
    (n_slices x H x W, ordered by axial index) and return per-subject score histograms."""
    out = {}
    for subject, pos in data.subject_ranges():
        maps, brains, segs = [], [], []
        for i in range(0, len(pos), batch_size):
            p = torch.from_numpy(pos[i:i + batch_size])
            img = data.image[p].to(device); brain = data.brain_mask[p].to(device)
            _, amap = reconstruct_and_score(model, img, brain, amp, median_k)
            maps.append(amap); brains.append(brain); segs.append(data.seg[p].to(device))
        vol_map, vol_brain, vol_seg = torch.cat(maps)[:, 0], torch.cat(brains)[:, 0], torch.cat(segs)[:, 0]
        out[subject] = score_histograms(vol_map, vol_brain, vol_seg)
    return out


def pool(hists: dict) -> tuple[np.ndarray, np.ndarray]:
    pos = np.sum([h[0] for h in hists.values()], axis=0)
    neg = np.sum([h[1] for h in hists.values()], axis=0)
    return pos, neg
