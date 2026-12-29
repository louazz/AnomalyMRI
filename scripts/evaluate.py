#!/usr/bin/env python
"""Evaluate trained models, aggregate over seeds, and draw qualitative figures.

  python scripts/evaluate.py                       # every runs/<model>/seed<k>/best.pt
  python scripts/evaluate.py --models dae --seeds 0
  python scripts/evaluate.py --figures_only

Per run (results/runs/<model>_seed<k>.json):
  thresholds  best-Dice threshold on BraTS VAL; unsupervised = 99th pct of IXI-val residuals
  BraTS test  pixel AUROC / AUPRC; Dice (pooled over all test voxels, and mean per-subject 3D)
              at both thresholds
  IXI test    % of brain voxels flagged at the unsupervised threshold (false positives)
results/table.csv: one row per model, mean and std over seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.data.dataset import load_split  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.anomaly import load_model, pool, reconstruct_and_score, subject_histograms  # noqa: E402
from src.eval.figures import qualitative_case  # noqa: E402

MODELS = ["ae", "vae", "dae"]
SPLITS = ["ixi_val", "ixi_test", "brats_val", "brats_test"]


def evaluate_run(ckpt: Path, data: dict, device) -> dict:
    model, meta = load_model(ckpt, device)
    h = {name: subject_histograms(model, data[name], device) for name in SPLITS}

    k_best, val_dice = M.best_dice_threshold(*pool(h["brats_val"]))
    ixi_val_all = np.sum(pool(h["ixi_val"]), axis=0)        # all IXI voxels are normal
    k_unsup = M.percentile_threshold(ixi_val_all, 99.0)

    pos, neg = pool(h["brats_test"])
    auroc, auprc = M.auroc_auprc(pos, neg)
    ixi_test_all = np.sum(pool(h["ixi_test"]), axis=0)
    res = {
        "model": meta["cfg"]["model"], "seed": meta["seed"], "best_epoch": meta["epoch"],
        "val_recon": meta["val_recon"],
        "thr_best": M.threshold_value(k_best), "thr_unsup": M.threshold_value(k_unsup),
        "brats_val_best_dice": val_dice,
        "auroc": auroc, "auprc": auprc,
        "dice_best": M.dice_at(pos, neg, k_best),
        "dice_unsup": M.dice_at(pos, neg, k_unsup),
        "dice_best_subj": float(np.mean([M.dice_at(p, n, k_best) for p, n in h["brats_test"].values()])),
        "dice_unsup_subj": float(np.mean([M.dice_at(p, n, k_unsup) for p, n in h["brats_test"].values()])),
        "fp_pct_ixi_test_unsup": 100 * M.flagged_fraction(ixi_test_all, k_unsup),
        "fp_pct_ixi_test_best": 100 * M.flagged_fraction(ixi_test_all, k_best),
        "brats_test_normal_flagged_pct_unsup": 100 * M.flagged_fraction(neg, k_unsup),
    }
    return res


def aggregate(rows: list[dict], out: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = ["auroc", "auprc", "dice_best", "dice_best_subj", "dice_unsup", "dice_unsup_subj",
               "fp_pct_ixi_test_unsup", "thr_best", "thr_unsup", "best_epoch"]
    g = df.groupby("model")
    table = pd.DataFrame({"n_seeds": g.size()})
    for m in metrics:
        table[f"{m}_mean"] = g[m].mean()
        table[f"{m}_std"] = g[m].std(ddof=1)
    table = table.reindex([m for m in MODELS if m in table.index]).reset_index()
    table.to_csv(out, index=False, float_format="%.4f")
    return table


@torch.no_grad()
def make_figures(data, device, out_dir: Path, run_results: dict, runs_dir: Path, n_cases: int = 10, seed: int = 0) -> None:
    """For n BraTS test subjects (fixed random choice), the axial slice with the largest tumour
    area: input | reconstruction | anomaly map | GT for every model (seed-0 checkpoints)."""
    test = data["brats_test"]
    rng = np.random.default_rng(seed)
    subjects = sorted(rng.choice(len(test.subjects), size=min(n_cases, len(test.subjects)), replace=False))
    models = {}
    for m in MODELS:
        ck = runs_dir / m / f"seed{seed}" / "best.pt"
        if ck.exists():
            models[m] = load_model(ck, device)[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in subjects:
        pos = np.nonzero(test.subject_idx == k)[0]
        i = pos[int(np.argmax(test.seg[pos].flatten(1).sum(1).numpy()))]
        img = test.image[i:i + 1].to(device); brain = test.brain_mask[i:i + 1].to(device)
        rows = []
        for m, model in models.items():
            x_hat, amap = reconstruct_and_score(model, img, brain)
            r = run_results.get(f"{m}_seed{seed}", {})
            rows.append({"model": m, "image": img[0, 0].float().cpu().numpy(), "recon": x_hat[0, 0].cpu().numpy(),
                         "amap": amap[0, 0].cpu().numpy(), "seg": test.seg[i, 0].numpy(),
                         "brain": brain[0, 0].cpu().numpy(), "thr": r.get("thr_best", 0.1),
                         "vmax": max(2 * r.get("thr_best", 0.1), 1e-3)})
        name = test.subjects[k]
        qualitative_case(f"{name} (BraTS test, axial slice {test.slice_idx[i]})", rows, out_dir / f"{name}.png")
        print(f"[fig] {out_dir / (name + '.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--processed_dir", default=str(ROOT / "data/processed_nyul"))
    ap.add_argument("--runs_dir", default=str(ROOT / "runs"))
    ap.add_argument("--results_dir", default=str(ROOT / "results"))
    ap.add_argument("--figures_only", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-evaluate runs that already have results")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir, results = Path(args.runs_dir), Path(args.results_dir)
    res_dir = results / "runs"; res_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for name in SPLITS:
        data[name] = load_split(name, args.processed_dir)
        print(f"[eval] {name}: {len(data[name].subjects)} subjects, {len(data[name])} slices")

    if not args.figures_only:
        for m in args.models:
            for s in args.seeds:
                ck = runs_dir / m / f"seed{s}" / "best.pt"
                out = res_dir / f"{m}_seed{s}.json"
                if not ck.exists():
                    print(f"[eval] missing {ck}, skipping"); continue
                if out.exists() and not args.force:
                    continue
                r = evaluate_run(ck, data, device)
                out.write_text(json.dumps(r, indent=1))
                print(f"[eval] {m} seed{s}: " + ", ".join(f"{k}={v:.4f}" for k, v in r.items()
                                                            if isinstance(v, float)), flush=True)

    all_res = {p.stem: json.loads(p.read_text()) for p in sorted(res_dir.glob("*.json"))}
    if all_res:
        table = aggregate(list(all_res.values()), results / "table.csv")
        pd.set_option("display.width", 200)
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    make_figures(data, device, results / "figures", all_res, runs_dir)


if __name__ == "__main__":
    main()
