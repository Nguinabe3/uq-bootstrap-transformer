# CAB-B: Conformalized Attention-modulated Block Bootstrap

Reference implementation for *Uncertainty Quantification in Multivariate
Time Series Forecasting with Transformers: A Bootstrap Approach*.

## Layout

```
code/
├── datasets/          # loading, preprocessing, synthetic generator
├── models/            # patch transformer (attention maps exposed)
├── bootstrap/         # CAB-B: MBB + attention modulation + conformal
├── losses/            # pinball / Gaussian NLL for baseline heads
├── utils/             # seeding, early stopping
├── configs/           # YAML experiment configs
├── train.py           # train point forecaster (early stopping, cosine LR)
├── test.py            # point-forecast metrics on test split
├── bootstrap.py       # fit CAB-B, evaluate intervals (+ablation flags)
├── inference.py       # single-window inference with trajectories
├── metrics.py         # MAE/MSE/…, PICP/PINAW/CWC/Winkler/CRPS/ECE, DM test
├── calibration.py     # reliability data, per-horizon coverage, online ACI
├── visualization.py   # uncertainty bands, reliability diagrams, diagnostics
└── requirements.txt
```

## Quick start (CPU, ~3 minutes)

```bash
pip install -r requirements.txt
python train.py     --config configs/synthetic.yaml
python bootstrap.py --config configs/synthetic.yaml --checkpoint runs/synthetic_best.pt
python visualization.py --arrays runs/synthetic_cab_mbb_arrays.npz --out figs
```

## Full benchmark run (GPU)

1. Download ETT (`ETTh1.csv`, …) from https://github.com/zhouhaoyi/ETDataset
   and the remaining benchmarks from the Autoformer/Time-Series-Library
   release; place CSVs under `data/`.
2. `python train.py --config configs/etth1.yaml`
3. `python bootstrap.py --config configs/etth1.yaml --checkpoint runs/etth1_H96_best.pt`

Ablations: `--variant iid|stationary`, `--no-attention`, `--no-conformal`.

## Reproducibility

All randomness flows through the `seed` field of the config (Python,
NumPy, PyTorch, cuDNN deterministic). Paper experiments use seeds
2021–2025. Each run writes its metrics JSON and interval arrays (NPZ)
to `out_dir`, from which every figure and table in the paper can be
regenerated with `visualization.py`.
