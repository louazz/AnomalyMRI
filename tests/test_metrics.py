"""Histogram metrics must agree with sklearn / direct computation on quantised scores."""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import check_disjoint, split_subjects  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.anomaly import median_filter2d  # noqa: E402


def _data(seed=0, n=200_000):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.05
    s = np.clip(rng.normal(0.05, 0.03, n) + y * rng.normal(0.08, 0.05, n), 0, 1)
    brain = rng.random(n) < 0.9
    return torch.tensor(s), torch.tensor(brain), torch.tensor(y)


def test_auroc_auprc_match_sklearn():
    s, b, y = _data()
    pos, neg = M.score_histograms(s, b, y)
    q = np.minimum((s[b].numpy() * M.N_BINS).astype(int), M.N_BINS - 1)  # same quantisation
    auroc, auprc = M.auroc_auprc(pos, neg)
    assert abs(auroc - roc_auc_score(y[b].numpy(), q)) < 1e-6
    assert abs(auprc - average_precision_score(y[b].numpy(), q)) < 1e-6


def test_dice_and_percentile():
    s, b, y = _data(1)
    pos, neg = M.score_histograms(s, b, y)
    k = 1234
    pred = (s[b] >= k / M.N_BINS).numpy(); t = y[b].numpy()
    dice = 2 * (pred & t).sum() / (pred.sum() + t.sum())
    assert abs(M.dice_at(pos, neg, k) - dice) < 1e-9
    kb, db = M.best_dice_threshold(pos, neg)
    assert db >= dice and abs(M.dice_at(pos, neg, kb) - db) < 1e-12
    allh = pos + neg
    k99 = M.percentile_threshold(allh, 99.0)
    assert M.flagged_fraction(allh, k99) <= 0.01 < M.flagged_fraction(allh, k99 - 1)


def test_median_filter_matches_scipy_inside():
    from scipy.ndimage import median_filter
    x = torch.rand(2, 1, 32, 32)
    ours = median_filter2d(x, 5).numpy()
    ref = np.stack([median_filter(x[i, 0].numpy(), size=5, mode="constant") for i in range(2)])[:, None]
    assert np.allclose(ours, ref)


def test_subject_splits_disjoint_and_complete():
    subs = [f"IXI{i:03d}" for i in range(578)]
    sp = split_subjects(subs, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42)
    check_disjoint(sp)
    assert sorted(sum(sp.values(), [])) == sorted(subs)
    assert [len(v) for v in sp.values()] == [462, 58, 58]


def test_nyul_maps_landmarks_and_is_monotone():
    from src.data import standardize as N
    rng = np.random.default_rng(0)
    brain = np.zeros((4, 32, 32), bool); brain[:, 4:28, 4:28] = True
    img = np.clip(rng.beta(2, 5, brain.shape), 0, 1) * brain            # skewed "subject"
    std = np.linspace(0.05, 0.95, len(N.DEFAULT_PERCENTILES))           # target landmarks
    lm = N.subject_landmarks(img, brain)
    out = N.apply_standardisation(img, brain, lm, std).astype(np.float64)
    assert out.min() >= 0 and out.max() <= 1 and not out[~brain].any()
    assert np.allclose(N.subject_landmarks(out, brain), std, atol=5e-3)  # landmarks land on the standard
    order = np.argsort(img[brain]); assert np.all(np.diff(out[brain][order]) >= -1e-3)  # monotone (fp16)
