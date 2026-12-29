#!/usr/bin/env python
"""Train one model for one or more seeds on healthy IXI slices.

  python scripts/train.py --config configs/dae.yaml                # all seeds in the config
  python scripts/train.py --config configs/ae.yaml --seeds 0       # a single seed
  python scripts/train.py --config configs/ae.yaml --smoke         # 2 epochs on 8 subjects (pipeline check)

Checkpoints/logs go to runs/<model>/seed<k>/{best.pt, log.csv, tb/, summary.json}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.train.trainer import train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--runs_dir", default=str(ROOT / "runs"))
    ap.add_argument("--smoke", action="store_true", help="2 epochs on 8 subjects, written to runs_smoke/")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["processed_dir"] = str(ROOT / cfg["processed_dir"])
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    runs = Path(args.runs_dir) if not args.smoke else ROOT / "runs_smoke"
    for seed in seeds:
        out = runs / cfg["model"] / f"seed{seed}"
        if (out / "summary.json").exists() and not args.smoke:
            print(f"[train] {out} already finished, skipping")
            continue
        s = train(cfg, seed, out, max_epochs=2 if args.smoke else None, max_subjects=8 if args.smoke else None)
        print(f"[train] done {out}: {s}")


if __name__ == "__main__":
    main()
