#!/usr/bin/env bash
# Train all models for all seeds (seed-major order: a complete AE/VAE/DAE comparison exists
# after the first three runs), then evaluate. Finished runs are skipped, so this is resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs
for seed in 0 1 2; do
  for m in ae vae dae; do
    $PY scripts/train.py --config configs/$m.yaml --seeds $seed 2>&1 | tee -a logs/train_${m}_seed${seed}.log
  done
done
$PY scripts/evaluate.py 2>&1 | tee logs/evaluate.log
