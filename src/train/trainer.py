"""
Training loop: Adam, mixed precision, early stopping on IXI-val reconstruction loss.
Only healthy IXI slices are ever loaded here.
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import load_split
from src.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate_loss(model, data, cfg, device) -> dict[str, float]:
    """Validation objective with a FIXED generator, so DAE noise / VAE sampling is
    identical every epoch and the early-stopping signal is not noisy."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(12345)
    sums, n = {}, 0
    for img, mask, _ in data.batches(cfg["batch_size"]):
        x = img.to(device, non_blocking=True).float(); m = mask.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cfg["amp"]):
            loss, logs = model.loss_and_logs(x, m, generator=gen)
        logs["loss"] = loss.item()
        for k, v in logs.items():
            sums[k] = sums.get(k, 0.0) + v * len(x)
        n += len(x)
    return {k: v / n for k, v in sums.items()}


def train(cfg: dict, seed: int, run_dir: str | Path, max_epochs: int | None = None,
          max_subjects: int | None = None) -> dict:
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {**cfg, "amp": bool(cfg.get("amp", True)) and device.type == "cuda"}
    max_epochs = max_epochs or cfg["epochs"]

    train_set = load_split("ixi_train", cfg["processed_dir"], max_subjects=max_subjects)
    val_set = load_split("ixi_val", cfg["processed_dir"], max_subjects=max_subjects)
    print(f"[train] {cfg['model']} seed={seed} train={len(train_set)} slices / {len(train_set.subjects)} subj, "
          f"val={len(val_set)} / {len(val_set.subjects)}; device={device} amp={cfg['amp']}", flush=True)

    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["amp"])
    gen_cpu = torch.Generator().manual_seed(seed)                 # shuffling
    gen_dev = torch.Generator(device=device).manual_seed(seed)    # noise / sampling

    writer = None
    if cfg.get("tensorboard", True):
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(run_dir / "tb")
        except ImportError:
            pass
    log_path = run_dir / "log.csv"
    best, best_epoch, bad_epochs, history = float("inf"), -1, 0, []
    with open(run_dir / "config.json", "w") as f:
        json.dump({**cfg, "seed": seed}, f, indent=1)

    for epoch in range(1, max_epochs + 1):
        model.train(); t0 = time.time(); sums, n = {}, 0
        for img, mask, _ in train_set.batches(cfg["batch_size"], shuffle=True, generator=gen_cpu):
            x = img.to(device, non_blocking=True).float(); m = mask.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cfg["amp"]):
                loss, logs = model.loss_and_logs(x, m, generator=gen_dev)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            logs["loss"] = loss.item()
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v * len(x)
            n += len(x)
        tr = {f"train_{k}": v / n for k, v in sums.items()}
        va = {f"val_{k}": v for k, v in evaluate_loss(model, val_set, cfg, device).items()}
        # Early stopping on the validation RECONSTRUCTION term (excludes the VAE's KL).
        score = va["val_recon"]
        improved = score < best - cfg.get("min_delta", 0.0)
        if improved:
            best, best_epoch, bad_epochs = score, epoch, 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "seed": seed, "epoch": epoch, "val_recon": score},
                       run_dir / "best.pt")
        else:
            bad_epochs += 1
        row = {"epoch": epoch, **tr, **va, "best_val_recon": best, "time_s": time.time() - t0}
        history.append(row)
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(history)
        if writer:
            for k, v in row.items():
                if k != "epoch":
                    writer.add_scalar(k, v, epoch)
        print(f"[train] ep {epoch:3d} " + " ".join(f"{k}={v:.5f}" for k, v in row.items() if k != "epoch")
              + (" *" if improved else ""), flush=True)
        if bad_epochs >= cfg["patience"]:
            print(f"[train] early stop: no val improvement for {cfg['patience']} epochs", flush=True)
            break
    if writer:
        writer.close()
    summary = {"best_epoch": best_epoch, "best_val_recon": best, "epochs_run": epoch}
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary
