#!/usr/bin/env python
"""Preprocess IXI (healthy) and BraTS (pathological) T2 volumes into 128x128 axial slices.

Stages (run in order; each is resumable and skips subjects already done):
  hdbet  HD-BET brain masks for raw IXI T2 volumes
  ixi    skull-strip + rigid/affine ANTs registration to SRI24 + normalise + slice
  brats  load (already SRI24, skull-stripped) + normalise + slice + binarise labels
  split  subject-level splits -> splits.json
  qc     print shapes / intensity ranges per split and save the domain-comparison PNG

  python scripts/preprocess.py --config configs/preprocess.yaml --stage all
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.data import preprocessing as P  # noqa: E402
from src.data.splits import check_disjoint, split_subjects  # noqa: E402


def ixi_volumes(cfg) -> dict[str, Path]:
    vols = {}
    for p in sorted(Path(cfg["ixi_raw"]).glob("IXI*-T2.nii.gz")):
        sid = P.ixi_subject_id(p)
        if sid in vols:
            raise RuntimeError(f"duplicate IXI subject {sid}")
        vols[sid] = p
    return vols


def hdbet_mask_path(cfg, raw: Path) -> Path:
    return Path(cfg["hdbet_dir"]) / raw.name.replace(".nii.gz", "_bet.nii.gz")


# --------------------------------------------------------------------------- stages


def stage_hdbet(cfg, device: str) -> None:
    hdbet = Path(sys.executable).parent / "hd-bet"
    hdbet = str(hdbet) if hdbet.exists() else shutil.which("hd-bet")
    if hdbet is None:
        raise SystemExit("HD-BET (`hd-bet` CLI) is not installed - refusing to skip skull-stripping.")
    vols = ixi_volumes(cfg)
    todo = [p for p in vols.values() if not hdbet_mask_path(cfg, p).exists()]
    print(f"[hdbet] {len(vols)} IXI volumes, {len(todo)} still to skull-strip")
    if not todo:
        return
    out = Path(cfg["hdbet_dir"]); out.mkdir(parents=True, exist_ok=True)
    # HD-BET processes a folder with one model load. Feeding it all 578 volumes at once
    # exhausted 15 GB of system RAM (its preprocessing workers queue every case), so run
    # it on small chunks staged via symlinks; this also makes interrupted runs resume.
    chunk = int(cfg.get("hdbet_chunk", 16))
    for i in range(0, len(todo), chunk):
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            for p in todo[i:i + chunk]:
                os.symlink(p.resolve(), Path(tmp) / p.name)
            cmd = [hdbet, "-i", tmp, "-o", str(out), "-device", device, "--save_bet_mask", "--no_bet_image"]
            if not cfg.get("hdbet_tta", True):
                cmd.append("--disable_tta")
            print(f"[hdbet] chunk {i // chunk + 1}/{-(-len(todo) // chunk)}", flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    missing = [p.name for p in todo if not hdbet_mask_path(cfg, p).exists()]
    if missing:
        raise RuntimeError(f"HD-BET produced no mask for {len(missing)} volumes, e.g. {missing[:3]}")


def _ixi_worker(sid: str, raw: str, mask: str, cfg: dict) -> dict:
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(cfg["threads_per_worker"])
    try:
        vol, brain, qc = P.register_ixi_to_atlas(raw, mask, cfg["atlas"], tuple(cfg["clip_percentiles"]))
        sl = P.extract_axial_slices(vol, brain, None, cfg["image_size"], cfg["min_brain_frac"])
        np.savez_compressed(Path(cfg["out_dir"]) / "ixi" / f"{sid}.npz", **sl)
        return {"subject": sid, "status": "ok", "n_slices": len(sl["image"]), **qc}
    except Exception as e:  # recorded in the QC table, never silently dropped
        traceback.print_exc()
        return {"subject": sid, "status": f"error: {e}", "n_slices": 0}


def stage_ixi(cfg, skip_missing: bool = False) -> None:
    out = Path(cfg["out_dir"]) / "ixi"; out.mkdir(parents=True, exist_ok=True)
    qc_path = Path(cfg["out_dir"]) / "ixi_qc.csv"
    qc = pd.read_csv(qc_path) if qc_path.exists() else pd.DataFrame(columns=["subject"])
    done = set(qc.loc[qc.get("status", pd.Series(dtype=str)) == "ok", "subject"]) if len(qc) else set()
    vols = ixi_volumes(cfg)
    todo = []
    for sid, raw in vols.items():
        if sid in done and (out / f"{sid}.npz").exists():
            continue
        m = hdbet_mask_path(cfg, raw)
        if not m.exists() and skip_missing:
            continue
        if not m.exists():
            raise SystemExit(f"no HD-BET mask for {sid}; run --stage hdbet first")
        todo.append((sid, str(raw), str(m)))
    print(f"[ixi] {len(vols)} subjects, {len(todo)} to register")
    rows = [r for _, r in qc.iterrows() if r["subject"] in done] if len(qc) else []
    rows = [dict(r) for r in rows]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        futs = [ex.submit(_ixi_worker, sid, raw, m, cfg) for sid, raw, m in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result(); rows.append(r)
            print(f"[ixi] {i}/{len(todo)} {r['subject']} {r['status']} dice={r.get('atlas_dice', float('nan')):.3f} "
                  f"slices={r['n_slices']}", flush=True)
            # save after every subject so a stopped run loses no finished work
            pd.DataFrame(rows).sort_values("subject").to_csv(qc_path, index=False)
    pd.DataFrame(rows).sort_values("subject").to_csv(qc_path, index=False)


def _brats_worker(s: dict, cfg: dict) -> dict:
    vol, brain, tumour = P.load_brats(s["t2"], s["seg"], tuple(cfg["clip_percentiles"]))
    sl = P.extract_axial_slices(vol, brain, tumour, cfg["image_size"], cfg["min_brain_frac"])
    np.savez_compressed(Path(cfg["out_dir"]) / "brats" / f"{s['subject']}.npz", **sl)
    return {"subject": s["subject"], "seg_source": s["seg_source"], "status": "ok", "n_slices": len(sl["image"]),
            "tumour_ml_3d": float(tumour.sum()) / 1000.0,
            "tumour_px_kept_slices": int(sl["seg"].sum()),
            "tumour_frac_in_kept_slices": float(tumour[:, :, sl["slice_idx"]].sum() / max(tumour.sum(), 1))}


def stage_brats(cfg) -> None:
    out = Path(cfg["out_dir"]) / "brats"; out.mkdir(parents=True, exist_ok=True)
    subjects = P.find_brats_subjects(cfg["brats_roots"])
    print(f"[brats] {len(subjects)} subjects")
    rows = []
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for i, f in enumerate(as_completed([ex.submit(_brats_worker, s, cfg) for s in subjects]), 1):
            rows.append(f.result())
            if i % 25 == 0:
                print(f"[brats] {i}/{len(subjects)}", flush=True)
    df = pd.DataFrame(rows).sort_values("subject")
    df.to_csv(Path(cfg["out_dir"]) / "brats_qc.csv", index=False)
    print(df.describe().T[["mean", "min", "max"]])


def stage_split(cfg) -> None:
    qc = pd.read_csv(Path(cfg["out_dir"]) / "ixi_qc.csv")
    ok = qc[(qc["status"] == "ok") & (qc["atlas_dice"] >= cfg["min_atlas_dice"])]
    bad = qc[~qc["subject"].isin(ok["subject"])]
    print(f"[split] IXI: {len(ok)} usable, {len(bad)} excluded by QC: {bad['subject'].tolist()}")
    brats = pd.read_csv(Path(cfg["out_dir"]) / "brats_qc.csv")
    ixi = split_subjects(ok["subject"].tolist(), cfg["ixi_split"], cfg["split_seed"])
    bra = split_subjects(brats["subject"].tolist(), cfg["brats_split"], cfg["split_seed"])
    splits = {f"ixi_{k}": v for k, v in ixi.items()} | {f"brats_{k}": v for k, v in bra.items()}
    check_disjoint(splits)
    with open(cfg["splits_file"], "w") as f:
        json.dump(splits, f, indent=1)
    print("[split]", {k: len(v) for k, v in splits.items()})


def stage_nyul(cfg) -> None:
    """Nyul histogram standardisation learned on IXI-train only; writes a parallel processed dir."""
    from src.data import standardize as N
    src, dst = Path(cfg["out_dir"]), Path(cfg["nyul"]["out_dir"])
    pct = tuple(cfg["nyul"].get("percentiles", N.DEFAULT_PERCENTILES))
    splits = json.load(open(cfg["splits_file"]))
    train_lm = []
    for sid in splits["ixi_train"]:
        d = np.load(src / "ixi" / f"{sid}.npz")
        train_lm.append(N.subject_landmarks(d["image"], d["brain_mask"], pct))
    std = N.learn_standard_scale(train_lm)
    print(f"[nyul] standard landmarks (from {len(train_lm)} IXI-train subjects) at p{list(pct)}:\n       {np.round(std, 3).tolist()}")
    rows = []
    for domain in ["ixi", "brats"]:
        (dst / domain).mkdir(parents=True, exist_ok=True)
        for f in sorted((src / domain).glob("*.npz")):
            d = dict(np.load(f))
            lm = N.subject_landmarks(d["image"], d["brain_mask"], pct)
            d["image"] = N.apply_standardisation(d["image"], d["brain_mask"], lm, std)
            np.savez_compressed(dst / domain / f.name, **d)
            rows.append({"domain": domain, "subject": f.stem, **{f"p{p}": v for p, v in zip(pct, lm)}})
    pd.DataFrame(rows).to_csv(dst / "nyul_subject_landmarks.csv", index=False)
    json.dump({"percentiles": list(pct), "standard_landmarks": std.tolist(), "learned_on": "ixi_train"},
              open(dst / "nyul_standard.json", "w"), indent=1)
    shutil.copy(cfg["splits_file"], dst / "splits.json")
    print(f"[nyul] wrote {len(rows)} subjects to {dst}")


def stage_qc(cfg, data_dir: str | None = None, tag: str = "") -> None:
    from src.data.dataset import load_split
    from src.eval.figures import domain_comparison_grid

    data_dir = data_dir or cfg["out_dir"]
    print(f"[qc] data: {data_dir}")
    print(f"{'split':<11}{'subj':>5}{'slices':>8}  shape            img[min,max]  brain-mean  p50/p99(brain)  tumour-px%")
    sets = {}
    for name in ["ixi_train", "ixi_val", "ixi_test", "brats_val", "brats_test"]:
        s = load_split(name, data_dir, Path(data_dir) / "splits.json"); sets[name] = s
        img = s.image.float(); b = s.brain_mask
        v = img[b]
        q = np.quantile(v[torch_randidx(len(v))].numpy(), [0.5, 0.99])
        tum = (s.seg.sum() / b.sum()).item() * 100
        print(f"{name:<11}{len(s.subjects):>5}{len(s):>8}  {tuple(s.image.shape)!s:<17}[{img.min():.2f},{img.max():.2f}]"
              f"   {v.mean():.3f}      {q[0]:.3f}/{q[1]:.3f}     {tum:.2f}")
    # domain shift check on HEALTHY tissue only (tumour voxels excluded from BraTS)
    for name, sel in [("IXI val", sets["ixi_val"].brain_mask),
                      ("BraTS val non-tumour", sets["brats_val"].brain_mask & ~sets["brats_val"].seg)]:
        src = sets["ixi_val"] if name.startswith("IXI") else sets["brats_val"]
        v = src.image.float()[sel].numpy()
        h, e = np.histogram(v, bins=200, range=(0, 1))
        print(f"[qc] {name:<22} tissue peak {e[h[5:].argmax() + 5]:.3f}  median {np.median(v):.3f}")
    out = ROOT / "results" / f"preprocessing_check{tag}.png"
    domain_comparison_grid(sets["ixi_train"], sets["brats_val"], out, n=8, seed=cfg["split_seed"])
    print(f"[qc] wrote {out}")


def torch_randidx(n: int, k: int = 2_000_000):
    rng = np.random.default_rng(0)
    return rng.choice(n, size=min(n, k), replace=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preprocess.yaml")
    ap.add_argument("--stage", default="all", choices=["all", "hdbet", "ixi", "brats", "split", "nyul", "qc"])
    ap.add_argument("--device", default="cuda", help="device for HD-BET (cuda or cpu)")
    ap.add_argument("--skip_missing", action="store_true",
                    help="ixi stage: only register subjects whose HD-BET mask exists (overlap with hdbet)")
    ap.add_argument("--workers", type=int, default=None, help="override config workers")
    ap.add_argument("--qc_data", choices=["final", "p1p99"], default="final",
                    help="qc stage: check the training data (Nyul if enabled) or the plain p1-p99 data")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.workers:
        cfg["workers"] = args.workers
    use_nyul = cfg.get("nyul", {}).get("enabled", False)
    stages = (["hdbet", "ixi", "brats", "split"] + (["nyul"] if use_nyul else []) + ["qc"]
              if args.stage == "all" else [args.stage])
    if use_nyul and args.qc_data == "final":
        qc_dir, qc_tag = cfg["nyul"]["out_dir"], "_nyul"
    else:
        qc_dir, qc_tag = cfg["out_dir"], "_p1p99"
    for st in stages:
        print(f"===== stage {st} =====", flush=True)
        {"hdbet": lambda: stage_hdbet(cfg, args.device), "ixi": lambda: stage_ixi(cfg, args.skip_missing),
         "brats": lambda: stage_brats(cfg), "split": lambda: stage_split(cfg), "nyul": lambda: stage_nyul(cfg),
         "qc": lambda: stage_qc(cfg, qc_dir, qc_tag)}[st]()


if __name__ == "__main__":
    main()
