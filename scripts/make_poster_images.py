#!/usr/bin/env python
"""Render the MRI thumbnails used in the poster pipeline diagram (poster/img/*.png).

One IXI subject and one BraTS subject are followed through every preprocessing stage, so
each thumbnail shows real intermediate data. No model outputs are drawn here.

  python scripts/make_poster_images.py [--ixi IXI002] [--brats TCGA-06-0162]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.data import preprocessing as P  # noqa: E402
from src.models import coarse_noise  # noqa: E402

IXI_C, BRATS_C, SEG_C, ATLAS_C = "#2a78d6", "#eb6834", "#2bb673", "#eb6834"


def save(img, out, contour=None, color=None, fill=None, lw=1.6, vmax=None):
    fig = plt.figure(figsize=(2.4, 2.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(img, cmap="gray", vmin=0, vmax=vmax if vmax is not None else np.percentile(img[img > 0], 99.5),
              interpolation="bilinear")
    if fill is not None:
        rgba = np.zeros((*fill.shape, 4)); rgba[fill > 0] = matplotlib.colors.to_rgba(color, 0.55)
        ax.imshow(rgba, interpolation="nearest")
    if contour is not None:
        ax.contour(contour.astype(float), levels=[0.5], colors=color, linewidths=lw)
    fig.savefig(out, facecolor="black"); plt.close(fig)
    print("wrote", out)


def raw_axial(path, z_frac):
    """Native-space axial slice of a raw (L,A,S-ish) volume, displayed anterior-up."""
    img = nib.as_closest_canonical(nib.load(path))
    vol = np.asarray(img.dataobj, dtype=np.float32)
    z = int(round(z_frac * (vol.shape[2] - 1)))
    return np.rot90(vol[:, :, z]), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ixi", default="IXI002")
    ap.add_argument("--brats", default="TCGA-06-0162")
    ap.add_argument("--z", type=int, default=84, help="SRI24 axial index for the processed slices")
    ap.add_argument("--out", default=str(ROOT / "poster" / "img"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/preprocess.yaml"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # ---------------- IXI: raw -> HD-BET -> registered
    raw = next(Path(ROOT / cfg["ixi_raw"]).glob(f"{args.ixi}-*-T2.nii.gz"))
    mask = ROOT / cfg["hdbet_dir"] / raw.name.replace(".nii.gz", "_bet.nii.gz")
    z_frac = 0.55
    sl, _ = raw_axial(raw, z_frac)
    ms, _ = raw_axial(mask, z_frac)
    save(sl, out / "ixi_raw.png")
    save(sl * (ms > 0), out / "ixi_bet.png", contour=ms > 0, color=IXI_C)

    reg, brain, _ = P.register_ixi_to_atlas(str(raw), str(mask), str(ROOT / cfg["atlas"]))
    atlas = np.asarray(nib.load(ROOT / cfg["atlas"]).dataobj)[..., 0]
    save(P.to_display(reg[:, :, args.z]), out / "ixi_reg.png",
         contour=P.to_display(atlas[:, :, args.z] > 0), color=ATLAS_C, vmax=1)

    # ---------------- processed 128x128 slices
    d = np.load(ROOT / cfg["out_dir"] / "ixi" / f"{args.ixi}.npz")
    i = int(np.nonzero(d["slice_idx"] == args.z)[0][0])
    ixi128 = d["image"][i].astype(np.float32)
    save(ixi128, out / "ixi_slice.png", vmax=1)

    # DAE training input: coarse noise inside the brain mask
    g = torch.Generator().manual_seed(3)
    x = torch.from_numpy(ixi128)[None, None]; m = torch.from_numpy(d["brain_mask"][i].astype(bool))[None, None]
    noisy = coarse_noise(x, m, 16, 0.2, g)[0, 0].numpy()
    save(np.clip(noisy, 0, 1), out / "dae_noisy.png", vmax=1)

    # ---------------- BraTS: T2 (+ tumour labels) -> binary mask -> processed slice
    bdir = next(p for r in cfg["brats_roots"] for p in [Path(ROOT / r) / args.brats] if p.exists())
    s = next(s for s in P.find_brats_subjects([bdir.parent]) if s["subject"] == args.brats)
    t2 = np.asarray(nib.load(s["t2"]).dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(s["seg"]).dataobj)
    zb = int((seg > 0).sum((0, 1)).argmax())
    t2s, segs = P.to_display(t2[:, :, zb]), P.to_display(seg[:, :, zb])
    save(t2s, out / "brats_raw.png")
    save(t2s, out / "brats_seg.png", fill=np.isin(segs, (1, 2, 4)), color=SEG_C, contour=segs > 0)

    b = np.load(ROOT / cfg["out_dir"] / "brats" / f"{args.brats}.npz")
    j = int(np.nonzero(b["slice_idx"] == zb)[0][0])
    save(b["image"][j].astype(np.float32), out / "brats_slice.png", contour=b["seg"][j], color=SEG_C, vmax=1)
    print(f"IXI {args.ixi} SRI24 z={args.z}; BraTS {args.brats} z={zb}")


if __name__ == "__main__":
    main()
