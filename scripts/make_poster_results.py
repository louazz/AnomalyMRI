#!/usr/bin/env python
"""Poster results figure: anomaly maps of AE / VAE / DAE (seed 0) on BraTS test cases.

  python scripts/make_poster_results.py   -> poster/img/results_examples.pdf (cases 3 and 4)
  python scripts/make_poster_results.py --cases 0 1 2 3 --out paper/fig/results_examples.pdf

Cases are taken from the fixed random choice used by evaluate.py (no cherry-picking);
the slice is the one with the largest tumour area. Each map is shown on [0, 2*tau_best] with
the tau_best (best BraTS-val Dice) contour in white; ground truth in green.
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

MODELS = [("ae", "AE"), ("vae", "VAE"), ("dae", "DAE")]


@torch.no_grad()
def main(cases=(2, 3), seed: int = 0, out: str = "poster/img/results_examples.pdf") -> None:
    """cases: positions (0-based) in the fixed random choice of 10 BraTS test subjects."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test = load_split("brats_test", str(ROOT / "data/processed_nyul"))
    rng = np.random.default_rng(seed)  # same choice as evaluate.make_figures
    chosen = sorted(rng.choice(len(test.subjects), size=10, replace=False))
    subjects = [chosen[c] for c in cases]
    n_cases = len(subjects)
    models = {m: load_model(ROOT / f"runs/{m}/seed{seed}/best.pt", device)[0] for m, _ in MODELS}
    thr = {m: json.loads((ROOT / f"results/runs/{m}_seed{seed}.json").read_text())["thr_best"] for m, _ in MODELS}

    cols = ["Input (T2)", "Ground truth"] + [f"{lab} anomaly map" for _, lab in MODELS]
    fig, axes = plt.subplots(n_cases, len(cols), figsize=(2.2 * len(cols), 2.2 * n_cases))
    for r, k in enumerate(subjects):
        pos = np.nonzero(test.subject_idx == k)[0]
        i = pos[int(np.argmax(test.seg[pos].flatten(1).sum(1).numpy()))]
        img = test.image[i:i + 1].to(device); brain = test.brain_mask[i:i + 1].to(device)
        x = img[0, 0].float().cpu().numpy(); seg = test.seg[i, 0].numpy()
        axes[r, 0].imshow(x, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].imshow(x, cmap="gray", vmin=0, vmax=1)
        axes[r, 1].contour(seg, levels=[0.5], colors=SEG_COLOR, linewidths=1.0)
        for c, (m, _) in enumerate(MODELS, start=2):
            _, amap = reconstruct_and_score(models[m], img, brain)
            a = amap[0, 0].float().cpu().numpy()
            axes[r, c].imshow(a, cmap="inferno", vmin=0, vmax=2 * thr[m])
            axes[r, c].contour(a >= thr[m], levels=[0.5], colors="white", linewidths=0.7)
            axes[r, c].contour(seg, levels=[0.5], colors=SEG_COLOR, linewidths=0.7, linestyles="dashed")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for c, t in enumerate(cols):
        axes[0, c].set_title(t, fontsize=10)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.2)
    out = ROOT / out; out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight", pad_inches=0.02)
    print(f"[poster] {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--out", default="poster/img/results_examples.pdf")
    a = ap.parse_args()
    main(tuple(a.cases), out=a.out)
