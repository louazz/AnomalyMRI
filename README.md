# Do healthy-only models find tumours?

Code for the paper **"Do healthy-only models find tumours? A controlled comparison of
reconstruction-based anomaly detection in brain MRI"**, published in the *International Journal
of Computing and Artificial Intelligence* 7(12):102–108 (2026).

**DOI:** [10.33545/27076571.2026.v7.i12a.96460](https://www.doi.org/10.33545/27076571.2026.v7.i12a.96460)

Three reconstruction models are trained **only on healthy brains** (IXI, T2-weighted). Tumours
in BraTS scans are then localised as regions the models fail to reconstruct. The models are
compared under identical data, preprocessing, architecture and evaluation:

| Model | Description |
|-------|-------------|
| **AE**  | Convolutional autoencoder with a 16×16×8 bottleneck (8× compression) |
| **VAE** | Variational autoencoder with the same backbone |
| **DAE** | U-Net denoising autoencoder trained to remove coarse noise (Kascenas et al., MIDL 2022) |

## Results (BraTS test set, 134 patients; IXI test set, 58 subjects; seed 0)

| Model | AUROC | AUPRC | Dice at τ_best (pooled) | Dice at τ99 (pooled) | IXI voxels flagged at τ99 (%) |
|-------|------:|------:|------:|------:|------:|
| AE  | 0.694 | 0.177 | 0.236 | 0.177 | 1.11 |
| VAE | 0.691 | 0.185 | 0.238 | 0.182 | 1.05 |
| DAE | **0.902** | **0.695** | **0.639** | **0.484** | **0.95** |

- **τ_best** is the threshold that gives the best Dice on BraTS validation patients. It is an
  upper bound, because it uses tumour labels.
- **τ99** is the 99th percentile of anomaly scores on healthy IXI validation scans. It uses no
  tumour labels.

The full table, including per-subject Dice, is in `results/table.csv`. Per-run metrics are in
`results/runs/`.

## Method in brief

1. **Preprocessing** (`src/data`):
   - IXI T2 volumes are skull-stripped with HD-BET and registered (rigid + affine, ANTsPy) to
     the SRI24 atlas used by BraTS.
   - Intensities are normalised to [0, 1] using the 1st–99th percentiles, then histogram
     standardised (Nyúl–Udupa, with landmarks learned on IXI-train only).
   - Volumes are cut into 128×128 axial slices that contain enough brain.
   - IXI is split 80/10/10 **by subject**. BraTS is split 20/80 into validation and test.
   - BraTS is never used for training.
2. **Training** (`src/models`, `src/train`):
   - Adam with learning rate 1e-4 and batch size 32.
   - Up to 100 epochs, with early stopping on the IXI validation loss.
   - Mixed precision.
   - DAE noise: N(0, 0.2²) on a 16×16 grid, bilinearly upsampled, randomly shifted and masked
     to the brain.
3. **Anomaly map** (`src/eval`): A = median₅ₓ₅(|x − x̂| ⊙ M_brain), where x is the input slice,
   x̂ its reconstruction and M_brain the brain mask.
4. **Evaluation**: voxel-level AUROC and AUPRC, plus Dice at both thresholds. Tumour labels
   1, 2 and 4 (whole tumour) are counted as positive.

## Repository layout

```
configs/        preprocess.yaml, ae.yaml, vae.yaml, dae.yaml
scripts/        preprocess.py, train.py, evaluate.py, run_all.sh, figure scripts
src/data/       preprocessing, subject-level splits, Nyúl standardisation, datasets
src/models/     shared backbone and AE / VAE / DAE
src/train/      training loop (early stopping, AMP, TensorBoard)
src/eval/       anomaly maps, metrics, figures
tests/          metric unit tests
results/        table.csv, per-run JSON, qualitative figures
```

## Installation

Tested with Python 3.13, PyTorch 2.7.1 + CUDA 11.8, on an RTX 3050 (4 GB).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

`torch` and `torchvision` must come from the same CUDA index. Otherwise HD-BET fails with
`operator torchvision::nms does not exist`.

## Data

The datasets are not included and must be downloaded separately.

- **IXI** T2 (healthy): <https://brain-development.org/ixi-dataset/>. Extract `IXI-T2.tar`
  into `data/raw/ixi_t2/`.
- **BraTS-TCGA** pre-operative GBM and LGG collections (the BraTS 2017 release, from TCIA).
  Set their paths under `brats_roots` in `configs/preprocess.yaml`.
- **SRI24 atlas** in BraTS space (Zenodo record 15927391). Save it as
  `data/atlas/brats_sri24_skullstripped.nii`.

## Usage

```bash
# 1. Preprocess (stages: hdbet, ixi, brats, split, nyul, qc; default all)
python scripts/preprocess.py --config configs/preprocess.yaml

# 2. Train one model (use --smoke for a quick 2-epoch check)
python scripts/train.py --config configs/dae.yaml --seeds 0

# 3. Evaluate the trained runs and write results/table.csv and the figures
python scripts/evaluate.py --models ae vae dae --seeds 0

# Or train every model for seeds 0, 1 and 2, then evaluate. Finished runs are skipped,
# so the script can be resumed.
bash scripts/run_all.sh

# Tests
pytest tests
```

Check the preprocessing figures in `results/preprocessing_check_*.png` before training.

## Citation

> Zaiter L. Do healthy-only models find tumours? A controlled comparison of
> reconstruction-based anomaly detection in brain MRI. Int J Comput Artif Intell.
> 2026;7(12):102–108. doi:10.33545/27076571.2026.v7.i12a.96460

```bibtex
@article{zaiter2026healthy,
  author  = {Zaiter, Louai},
  title   = {Do healthy-only models find tumours? {A} controlled comparison of
             reconstruction-based anomaly detection in brain {MRI}},
  journal = {International Journal of Computing and Artificial Intelligence},
  year    = {2026},
  volume  = {7},
  number  = {12},
  pages   = {102--108},
  doi     = {10.33545/27076571.2026.v7.i12a.96460}
}
```
