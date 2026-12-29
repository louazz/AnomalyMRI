"""Voxel-level metrics from score histograms.

Anomaly scores lie in [0, 1]; they are quantised into N_BINS bins (resolution 1e-4) and we
keep, per subject, the histogram of scores of anomalous (tumour) and normal brain voxels.
Threshold index k means "voxel is flagged if its bin >= k", i.e. score >= k / N_BINS.
Everything below (AUROC, AUPRC, Dice at any threshold, percentiles, false-positive rates)
is exact with respect to this quantisation, and memory stays O(subjects x bins) instead of
O(voxels) (~65M brain voxels in the BraTS test split).

Only voxels INSIDE the brain mask are counted, so background never inflates AUROC.
"""
from __future__ import annotations

import numpy as np
import torch

N_BINS = 10_000


def score_histograms(score: torch.Tensor, brain: torch.Tensor, label: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(pos_hist, neg_hist) over brain voxels of one subject/volume."""
    b = brain.bool()
    s = score[b].float().clamp_(0, 1)
    y = label.bool()[b]
    idx = (s * N_BINS).long().clamp_(max=N_BINS - 1)
    pos = torch.bincount(idx[y], minlength=N_BINS)
    neg = torch.bincount(idx[~y], minlength=N_BINS)
    return pos.cpu().numpy().astype(np.int64), neg.cpu().numpy().astype(np.int64)


def _flagged_counts(hist: np.ndarray) -> np.ndarray:
    """flagged[k] = #voxels with bin >= k, for k = 0..N_BINS (flagged[N_BINS] = 0)."""
    return np.concatenate([np.cumsum(hist[::-1])[::-1], [0]])


def auroc_auprc(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    tp = _flagged_counts(pos)[::-1].astype(np.float64)  # thresholds from strict to lenient
    fp = _flagged_counts(neg)[::-1].astype(np.float64)
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return float("nan"), float("nan")
    tpr, fpr = tp / P, fp / N
    auroc = float(np.trapezoid(tpr, fpr))
    # Average precision (step-wise, ties within a bin form one operating point, as sklearn).
    prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
    auprc = float(np.sum(np.diff(tpr) * prec[1:]))
    return auroc, auprc


def dice_curve(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Dice for every threshold index k = 0..N_BINS."""
    tp = _flagged_counts(pos).astype(np.float64)
    fp = _flagged_counts(neg).astype(np.float64)
    fn = pos.sum() - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.ones_like(tp), where=denom > 0)


def best_dice_threshold(pos: np.ndarray, neg: np.ndarray) -> tuple[int, float]:
    d = dice_curve(pos, neg)
    k = int(np.argmax(d))
    return k, float(d[k])


def percentile_threshold(neg: np.ndarray, q: float) -> int:
    """Smallest k such that at most (100 - q)% of voxels have score >= k / N_BINS."""
    flagged = _flagged_counts(neg) / neg.sum()
    return int(np.argmax(flagged <= (100.0 - q) / 100.0))


def flagged_fraction(hist_total: np.ndarray, k: int) -> float:
    return float(hist_total[k:].sum() / hist_total.sum())


def dice_at(pos: np.ndarray, neg: np.ndarray, k: int) -> float:
    return float(dice_curve(pos, neg)[k])


def threshold_value(k: int) -> float:
    return k / N_BINS
