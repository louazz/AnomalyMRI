#!/usr/bin/env python
"""DAE examples: input | DAE reconstruction | anomaly heatmap, for 4 BraTS test patients.

  python scripts/make_dae_figure.py            -> results/figures/dae_examples.{pdf,png}
  python scripts/make_dae_figure.py --cases 1 --out results/figures/dae_patient2.pdf

Same 4 patients as the paper figure (first 4 of evaluate.py's fixed random choice), slice with the
largest tumour area. Heatmap: anomaly map on [0, 2*tau_best]; white = above tau_best (best
BraTS-val Dice threshold); green dashed = ground-truth tumour.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.dataset import load_split  # noqa: E402
from src.eval.anomaly import load_model, reconstruct_and_score  # noqa: E402
from src.eval.figures import SEG_COLOR  # noqa: E402


@torch.no_grad()
def main(cases=(0, 1, 2, 3), seed: int = 0, out: str = "results/figures/dae_examples.pdf") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = load_split("brats_test", str(ROOT / "data/processed_nyul"))
    rng = np.random.default_rng(seed)  # same choice as evaluate.make_figures
    chosen = sorted(rng.choice(len(test.subjects), size=10, replace=False))
    model = load_model(ROOT / f"runs/dae/seed{seed}/best.pt", device)[0]
    thr = json.loads((ROOT / f"results/runs/dae_seed{seed}.json").read_text())["thr_best"]

    n = len(cases)
    fig, axes = plt.subplots(n, 3, figsize=(7.2, 2.4 * n), squeeze=False)
    for r, c in enumerate(cases):
        k = chosen[c]
        pos = np.nonzero(test.subject_idx == k)[0]
        i = pos[int(np.argmax(test.seg[pos].flatten(1).sum(1).numpy()))]
        img = test.image[i:i + 1].to(device); brain = test.brain_mask[i:i + 1].to(device)
        x_hat, amap = reconstruct_and_score(model, img, brain)
        x = img[0, 0].float().cpu().numpy(); seg = test.seg[i, 0].numpy()
        rec = (x_hat[0, 0].cpu().numpy() * brain[0, 0].float().cpu().numpy()).clip(0, 1)
        a = amap[0, 0].float().cpu().numpy()

        axes[r, 0].imshow(x, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].imshow(rec, cmap="gray", vmin=0, vmax=1)
        im = axes[r, 2].imshow(a, cmap="inferno", vmin=0, vmax=2 * thr)
        axes[r, 2].contour(a >= thr, levels=[0.5], colors="white", linewidths=0.8)
        axes[r, 2].contour(seg, levels=[0.5], colors=SEG_COLOR, linewidths=0.9, linestyles="dashed")
        axes[r, 0].set_ylabel(f"Patient {c + 1}", fontsize=10)
        cax = axes[r, 2].inset_axes([1.04, 0.0, 0.05, 1.0])   # outside the panel: all images same size
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=7)

    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for c, t in enumerate(["Input MRI (T2)", "DAE reconstruction", "Anomaly heatmap"]):
        axes[0, c].set_title(t, fontsize=11)
    fig.text(0.5, 0.005 if n > 1 else -0.02, "Heatmap: white = detected region (above threshold); green dashed = true tumour",
             ha="center", fontsize=8, color="#52514E")
    fig.tight_layout(rect=(0, 0.02, 1, 1), pad=0.3, w_pad=0.4, h_pad=0.4)
    out = ROOT / out; out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    print(f"[fig] {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="+", default=[0, 1, 2, 3], help="0-based positions")
    ap.add_argument("--out", default="results/figures/dae_examples.pdf")
    a = ap.parse_args()
    main(tuple(a.cases), out=a.out)
