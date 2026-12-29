"""Figures: preprocessing domain check and qualitative anomaly maps."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Chart chrome (reference palette): categorical slot 1/2 for IXI/BraTS, neutral inks.
C_IXI, C_BRATS = "#2a78d6", "#eb6834"
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
SEG_COLOR = "#2bb673"  # ground-truth contour (only overlay colour on grayscale panels)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
})


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _img(ax, a, title=None, **kw):
    ax.imshow(a, cmap=kw.pop("cmap", "gray"), interpolation="nearest", **kw)
    _bare(ax)
    if title:
        ax.set_title(title, fontsize=8, color=INK2)


def domain_comparison_grid(ixi, brats, out: str | Path, n: int = 8, seed: int = 0) -> None:
    """Random IXI vs BraTS slices at matched axial positions (same SRI24 slice index), plus
    the brain-voxel intensity histograms of both domains, to check orientation, contrast and
    intensity range match."""
    rng = np.random.default_rng(seed)
    common = np.intersect1d(np.unique(ixi.slice_idx), np.unique(brats.slice_idx))
    zs = np.sort(rng.choice(common, size=n, replace=False))
    fig = plt.figure(figsize=(n * 1.45, 5.6), layout="constrained")
    gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.95])
    for j, z in enumerate(zs):
        for row, (data, name, col) in enumerate([(ixi, "IXI", C_IXI), (brats, "BraTS", C_BRATS)]):
            cand = np.nonzero(data.slice_idx == z)[0]
            i = rng.choice(cand)
            ax = fig.add_subplot(gs[row, j])
            _img(ax, data.image[i, 0].float().numpy(), vmin=0, vmax=1)
            if name == "BraTS" and data.seg[i, 0].any():
                ax.contour(data.seg[i, 0].numpy(), levels=[0.5], colors=SEG_COLOR, linewidths=0.6)
            ax.set_title(f"{name} {data.subjects[data.subject_idx[i]]}\nz={z}", fontsize=6.5, color=INK2)
    ax = fig.add_subplot(gs[2, :])
    bins = np.linspace(0, 1, 101)
    for data, name, col in [(ixi, "IXI train (healthy)", C_IXI), (brats, "BraTS val (tumour)", C_BRATS)]:
        v = data.image[data.brain_mask].float().numpy()
        v = np.random.default_rng(0).choice(v, size=min(len(v), 2_000_000), replace=False)
        ax.hist(v, bins=bins, density=True, histtype="step", linewidth=2, color=col, label=name)
    ax.set_xlabel("normalised intensity inside brain mask"); ax.set_ylabel("density")
    ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Preprocessing check: IXI vs BraTS at matched SRI24 axial slices (green = tumour)",
                 fontsize=10, color=INK)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def qualitative_case(subject: str, rows: list[dict], out: str | Path) -> None:
    """One BraTS test slice; one row per model: input | reconstruction | anomaly map | ground truth.
    rows: {model, image, recon, amap, seg, brain, thr, vmax}"""
    fig, axes = plt.subplots(len(rows), 4, figsize=(7.2, 1.9 * len(rows) + 0.35), layout="constrained",
                             squeeze=False)
    for r, row in enumerate(rows):
        _img(axes[r, 0], row["image"], vmin=0, vmax=1)
        _img(axes[r, 1], np.clip(row["recon"], 0, 1) * row["brain"], vmin=0, vmax=1)
        im = axes[r, 2].imshow(row["amap"], cmap="inferno", vmin=0, vmax=row["vmax"], interpolation="nearest")
        axes[r, 2].contour(row["amap"] >= row["thr"], levels=[0.5], colors="white", linewidths=0.6)
        _bare(axes[r, 2])
        _img(axes[r, 3], row["image"], vmin=0, vmax=1)
        axes[r, 3].contour(row["seg"], levels=[0.5], colors=SEG_COLOR, linewidths=0.8)
        fig.colorbar(im, ax=axes[r, 2], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        axes[r, 0].set_ylabel(row["model"].upper(), fontsize=9, color=INK)
        if r == 0:
            for c, t in enumerate(["input", "reconstruction", "anomaly map\n(white: best-Dice thr.)",
                                   "ground truth"]):
                axes[r, c].set_title(t, fontsize=8, color=INK2)
    fig.suptitle(f"{subject}", fontsize=9, color=INK)
    fig.savefig(out, dpi=150)
    plt.close(fig)
