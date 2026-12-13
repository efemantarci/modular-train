# Handoff: multi-Tx localization audit and error-floor analysis

Instructions for an agent (or a person) setting this work up on a local machine.
All paths are relative to the repository root unless stated otherwise.

## 0. What was done

* Audited the training/eval code and fixed bugs → `multi-tx/FINDINGS.md`.
* Derived the exact molecule hitting density (angle + time) on the absorbing
  spherical receiver, the Cramér–Rao bound, the Bayes risk (best achievable error
  for any method) and a physics maximum-likelihood estimator (MLE) that reaches it
  → `multi-tx/analysis/minimum_error.md`.
* Key numbers (2 Tx, N = 10 000, T = 1 s, paper's 2000 test scenes):

  | Method | MAPE | Angle error |
  |---|---|---|
  | K-means | 12.9% | 7.0° |
  | Paper (AngleNN + SizeNN) | 3.91% | 1.95° |
  | DETR run k1nz7ccj | 4.31% | — |
  | Physics MLE, no training (synthetic / 10 real scenes) | 1.76% / 1.93% | 0.93° / 1.05° |
  | Best achievable, any method (Bayes risk) | ≈ 1.72% | ≈ 0.93° |
  | Same, if each molecule's source were known | 1.35% | 0.72° |

## 1. Get the code

```bash
git clone -b claude/tender-heisenberg-pduz0x https://github.com/efemantarci/modular-train.git
cd modular-train
```

If the repository is already cloned:

```bash
git fetch origin claude/tender-heisenberg-pduz0x && git checkout claude/tender-heisenberg-pduz0x
```

## 2. Session files (zip from the chat)

The user downloads `multi-tx-session-files.zip` (66 MB) from the Claude chat and
gives you its path. Unzip it into `multi-tx/session_files/` (ignored by git; do not
commit it, it holds third-party PDFs):

```bash
mkdir -p multi-tx/session_files && unzip -q <path-to>/multi-tx-session-files.zip -d multi-tx/session_files
```

Contents:

| Path in zip | What |
|---|---|
| `lit/*.pdf` | 13 open-access papers (index: `multi-tx/literature/README.md`) |
| `wb_results/<Project>_<runid>/test_results.csv` | Per-sample test outputs of 13 W&B runs (entity `efemantaroglu-bo-azi-i-niversitesi`, project = folder prefix) |
| `repro/{asrun,fair,clean}/` | Re-runs of the paper notebook with three train/val/test splits (incl. 15 MB intermediate CSVs) |
| `*.csv` | Same result tables as `multi-tx/analysis/results/` plus scratch runs |
| `bundle_src/scratch_scripts/` | Scratch scripts; the maintained versions are in `multi-tx/analysis/` |

Not in the zip: `density_bank.npz` (277 MB). It is rebuilt automatically on the
first run of any analysis script (~3 min, step 5).

## 3. Paper dataset

The analysis reads the paper repository's `dataset/` (config.csv with the Tx
positions of all 10 000 scenes, raw hit CSVs `0.csv` … `9.csv`,
`angle_results/all_results_enhanced.csv`):

```bash
git clone https://github.com/nanonetworking/multitx-cluster-guided.git ../multitx-cluster-guided
export PAPER_REPO=$(cd ../multitx-cluster-guided && pwd)
```

The scripts default to cloud-session paths (`/home/user/...`); always pass
`--config` / `--raw_dir` as below.

## 4. Python environment

```bash
pip install numpy scipy pandas matplotlib healpy
```

For the paper re-run (step 6) also `torch scikit-learn`; for training the DETR
models see `multi-tx/CLAUDE.md` (`torch hydra-core wandb geomloss`).

## 5. Reproduce the analysis

Run from `multi-tx/analysis/`. `SPLIT` is the paper's exact 80/20 split
(its `test` rows are the 2000 test scenes):

```bash
cd multi-tx/analysis
SPLIT=repro/asrun/train_val_test_split_2Tx.csv
```

| Command | Expected | Time |
|---|---|---|
| `python crb_single.py` | single-Tx bound table vs distance (angle 0.04°–1.5°) | ~30 s |
| `python crb_mixture.py --config $PAPER_REPO/dataset/config.csv --scenes $SPLIT --cache density_bank.npz --out crb.csv` | builds `density_bank.npz`; mean `mape` ≈ 1.70, `angle` ≈ 0.93, `mape_labeled` ≈ 1.35 | 3 min + 2 min |
| `python mle.py --cache density_bank.npz --raw_dir $PAPER_REPO/dataset` | MLE on the 10 raw scenes: ≈ 1.93% / 1.05° | ~1 min |
| `python mle.py --cache density_bank.npz --raw_dir $PAPER_REPO/dataset --synthetic 400 --scenes $SPLIT` | ≈ 1.76% / 0.93° | ~30 min |
| `python bayes_risk.py --cache density_bank.npz --config $PAPER_REPO/dataset/config.csv --scenes $SPLIT --n_random 60` | posterior expected loss ≈ bound on the same scenes (ratio ≈ 1.0) | ~30 s / scene |
| `python counterexample.py --cache density_bank.npz` | `figures/counterexample.png` | ~30 s |
| `python separation.py --cache density_bank.npz --detr_csv results/crb_vs_detr_2000.csv` | `figures/separation.png` | ~1 min |
| `python nearfar_mle.py --cache density_bank.npz` | near/far pairs in the same direction: ≈ 2.4%, 2.4%, 1.7% | ~1 min |

Saved outputs of all of these are in `multi-tx/analysis/results/` (see its README).

## 6. Re-run the paper's own pipeline (optional)

```bash
cd multi-tx/analysis/repro/asrun
PAPER_REPO=$PAPER_REPO python ../harness.py asrun 42
```

Variants: `asrun` (as published, test set used for validation) → 3.91% / 1.95°;
`fair` (same test set, validation from train) → 3.97% / 1.97°;
`clean` (70/15/15) → 4.30% / 2.02°. The first run writes a 15 MB
`size_estimation_2Tx.csv` into the working directory. Logs of the cloud runs are
next to the harness.

## 7. File map

| Path | What |
|---|---|
| `multi-tx/FINDINGS.md` | Audit log: bugs found, fixes, training speed, paper reproduction |
| `multi-tx/analysis/minimum_error.md` | Derivation and results of the bounds, MLE, Bayes risk |
| `multi-tx/analysis/hitting_density.py` | Exact hit density: Legendre series, k_ℓ-ratio recurrence, Talbot inversion |
| `multi-tx/analysis/crb_single.py`, `crb_mixture.py` | Single-Tx and 2-Tx (unlabeled) Cramér–Rao bounds |
| `multi-tx/analysis/mle.py`, `bayes_risk.py` | Physics MLE; Bayes risk by posterior importance sampling |
| `multi-tx/analysis/counterexample.py`, `separation.py`, `nearfar_mle.py` | Figures and checks in `analysis/figures/` |
| `multi-tx/analysis/results/` | Result CSVs |
| `multi-tx/literature/README.md` | Related-work index; marks papers still to download |
| `multi-tx/src/...`, `multi-tx/configs/colab_v2_packed.yaml` | Training fixes, packed dataset, Colab config |

## 8. Open items

* Download the paywalled papers marked **need** in `multi-tx/literature/README.md`
  (user puts them in a shared folder). Priority: Yetimoglu et al. 2022 (DSP),
  Zabini 2024 (TMBMC), Yin 1999 and Betz–Gzyl 1994 (exact hitting law, to check
  novelty of the exact Legendre coefficients).
* Run the MLE on the full real `uniform_test` set (raw CSVs are in the user's
  Google Drive `cluster` folder).
* Bounds for the 3-Tx and 4-Tx sets (same code, K-component mixture).
* Retrain DETR with the fixes (`configs/colab_v2_packed.yaml`) and compare with the bound.

## Notes

* Never commit PDFs, `density_bank.npz` or `session_files/`.
* W&B: use the user's own `wandb login`; never write keys into files.
