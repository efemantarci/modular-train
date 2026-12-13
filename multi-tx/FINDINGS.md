# Audit log: multi-Tx localization (DETR on HEALPix) vs. the clustering-guided paper

Date of audit: 2026-12-13. Everything below was re-run from the data and the W&B
runs; numbers are reproducible with the scripts referenced.

Problem: absorbing spherical receiver (r = 5 µm) at the origin, D = 79.4 µm²/s,
each Tx releases N = 10 000 molecules at t = 0, observation up to T = 1 s,
Tx distance 5.3–15 µm, uniform directions. Input: hit points (x, y, z, t).
Metric: MAPE = mean ‖p̂ − p‖ / ‖p‖ after Hungarian matching, and angle error.

## 1. Headline numbers (2 Tx, paper's `uniform_test` scenes)

| Method | Test scenes | MAPE (mean / median) | Angle |
|---|---|---|---|
| K-means centroids + erfc inversion (raw) | all 10k | 12.66% | 6.92° |
| Paper (AngleNN + SizeNN), as reported | 2000 | 3.99% | ~1.9° |
| Paper pipeline re-run, exactly as it was run (80/20, test used as validation) | same 2000 | 3.91% | 1.95° |
| Paper pipeline re-run, same 2000 test, validation carved from train | same 2000 | **3.97%** | 1.97° |
| Paper pipeline re-run, 70/15/15 split currently in the notebook | other 1500 | 4.30% | 2.02° |
| DETR `TemporalDETRHEALPix_v2` (W&B `k1nz7ccj`) | all 10k | 4.31% / 3.56% | 2.14° |
| same DETR | paper's 2000 | 4.34% | 2.15° |
| same DETR | other 1500 | 4.24% | 2.08° |
| DETR `SphericalTemporalDETR` (W&B `7zy1r601`) | all 10k | 4.78% / 4.09% | 2.12° |

The DETR and the paper method are statistically tied. The DETR results above come
from a model trained with the bugs in section 3.

## 2. The paper (nanonetworking/multitx-cluster-guided)

* The reported test set is the 80/20 split with `random_state=42`: re-running gives
  raw K-means 12.861% / 7.038°, identical to the notebook output.
* Methodology issue: the run behind the paper had **no validation set**
  (`train N=8000, test N=2000`); the test set selected AngleNN's best epoch and
  drove SizeNN's early stopping / LR schedule. The notebook code in the repo
  (70/15/15) is not the code that produced the printed outputs.
* Impact is negligible: with a proper validation split on the same test set,
  3.97% instead of 3.91%. The paper's result stands.
* The 2000-scene subset is slightly easier than average (4.30% on another 1500).
* `angle_error_deg` normalises its inputs in place (no effect on reported numbers).

## 3. Bugs found in this repo (status on this branch)

Accuracy-relevant
1. **Flip augmentation scrambled the maps** (`src/datasets/utils.py`). Maps are
   NESTED, the flips used RING indices: a point source moves ~46° on average,
   only 14% of blobs stay coherent; with two independent 50% flips, 75% of
   training samples were scrambled. The model learned to undo the 3 fixed
   permutations (test without flips: 4.43% on 10 raw scenes, with correct flips
   ~5%, random permutation 89%). **Fixed** (nest-aware, cached permutation).
2. **Validation set was augmented** (same `random_split` of the augmented
   dataset) and the split changed on every resume. **Fixed** (seeded split,
   augmentation-free copy for validation).
3. `kmeans.py` read column 3 (time) as `tx_index`: hit_counts[:,0] = total hits,
   hit_counts[:,1] ≈ 0 in `dataset_uniform_*.h5`. **Fixed** (uses `tx_index`).
   The existing h5 files must be regenerated.
4. `PreprocessedHEALPixKMeansDataset`: K-means centroids are not aligned with the
   Tx order (swapped in exactly 50% of scenes; 51° error if taken in Tx order vs.
   7° matched). Explains W&B `kmeans_angular_error ≈ 48°`. **Not fixed** (needs a
   matching step when building targets).
5. `configs/multihead_kmeans_full.yaml`: test `healpix_path` (old_team 2tx) does not
   match `kmeans_path` (uniform_test) → targets of a different scene set
   (W&B divxcg86: 125% MAPE). **Not fixed** (correct cluster paths unknown).

Evaluation / logging
6. Dynamic testers (`dynamic_transmitter_tester*.py`) computed MAPE without
   matching and divided by zero-padded targets (W&B showed 1e9 %, 36%, 110%).
   Recomputed: e.g. lrtnzdl7 18.2 / 19.9 / 20.4% (2/3/4 Tx, medians 3.8 / 5.5 /
   7.0%). **Fixed** (`compute_matched_mape`).
7. `validate()`: the overall `mape` was attached by an `elif` to the wrong `if`
   and never logged (only `mape_tx0/1`). **Fixed.**
8. `test()` evaluated the last-epoch model, not `ckpt_best.pth`. **Fixed.**
9. Val/test loaders shuffled, so the `index` column of `test_results.csv` was a
   batch position, not the scene id. **Fixed** (no shuffle for val/test).
10. TwoTxDirectTest `pgvacann` (119.9%) used a test config with nf=10 and
    hidden 64 vs. training nf=1 / hidden 256 (source run deleted).

Speed
11. **`train_batch` ran the model twice per batch**: once under `autocast`
    (result only used for a NaN check), then again in fp32 for backward; the
    GradScaler was commented out, so AMP never trained. Also ~2× activation
    memory (14 GB at bs=128). **Fixed** (one autocast forward + GradScaler,
    unscale before clipping, `amp: false` to disable).
12. W&B system metrics: GPU 88–97% busy → compute-bound. k1nz7ccj: 378 s/epoch ×
    190 epochs ≈ 20 h; 7zy1r601: 1127 s/epoch ≈ 90 h (TITAN RTX, fp32).
13. Architecture cost: the encoder runs on each of the 20 time frames separately
    (B×20 sequences) and the decoder attends to 960 tokens. Merging time early
    (time bins as channels / temporal pooling) would cut most of the compute.
14. `ChamferLoss` looped over the batch in Python: 11.7 ms vs 0.17 ms per batch
    (CPU, bs=128) vectorised. **Fixed.**
15. `wandb.watch(log="all", log_freq=10)`: now `wandb_watch` /
    `wandb_watch_freq` config keys (default freq 100).
16. `sphericalConv.neighbours` was a plain tensor (host→device copy every
    forward). **Fixed** (non-persistent buffer; old checkpoints still load).
17. Colab: 100k separate `.h5` files are very slow from Drive. Added
    `src/pack_healpix_dataset.py` + `datasets.PackedHEALPixDataset` (one
    float16 array, ~3 GB for 100k scenes) and `configs/colab_v2_packed.yaml`.
18. Learning curve (k1nz7ccj): val loss 2.2 at epoch 30 → 0.95 at epoch 150,
    improving mainly as the LR decays; a fixed cosine schedule (~100 epochs) is
    the way to bound training time.

Checked and **not** a problem
* Train/test overlap: 0 shared scenes; no duplicates in train.
* Only using hits with t < 0.5 s: with true hit labels the direction error is
  1.04° (t < 0.5 s) vs 1.05° (t < 1 s) and the count-based distance floor 0.52%
  vs 0.56%. Late hits are diffuse and add almost no information.
* Raw hits vs. diffusion theory: counts match F_hit (fitted N ≈ 9828, r ≈ 5.06),
  hit-time distributions pass KS tests except a slight deviation for very close Tx.

## 4. Where the error comes from, and the floor

Full derivation in `analysis/minimum_error.md`. The exact hitting density of a
point source on an absorbing sphere (Laplace-domain Legendre series, validated
against the raw simulator hits) gives the Cramér–Rao bound:

* 2 Tx, unlabeled hits, paper's 2000 test scenes: **1.70% MAPE / 0.93°** is
  the floor (1.35% / 0.72° if every hit's source were known).
* A physics maximum-likelihood estimator (no training, ~0.35 s/scene) reaches
  it: 1.76% / 0.93° on 400 synthetic test scenes, 1.93% / 1.05° on the 10 real
  raw scenes (bound for those: 1.65% / 0.90°).
* The DETR (4.34%) and the paper (3.97%) are ≈2.5× above the floor; the DETR is
  14× above it for Tx at 5–7 µm (absolute-µm loss).
* The DETR input (HEALPix nside=8 × 20 bins, 0.5 s) keeps almost all the
  information: it is not the bottleneck.

## 5. Related: arXiv 2609.12089

"Receiver-Surface Hit Patterns via Legendre Approximation for Molecular Signal
Detection" (Bastug, Ozbey, Yilmaz, Sep 2026). Single Tx at a known position,
detection (BCSK), not localization: the angular hit density around the Tx
direction per time bin is a Legendre series in cos θ; used in LRT / Viterbi
detectors; beats count-only detection. Lists multi-Tx localization as future
work. Its density is the per-Tx likelihood needed for a maximum-likelihood multi-Tx
localizer; `analysis/` uses the exact (analytic) version of that density.

## 6. Verification of the fixes (CPU)

* End-to-end smoke run of `modular_trainer_regression.py` on a synthetic
  48-scene dataset: trains, validates (overall `mape` now logged), tests the best
  checkpoint, exports ONNX.
* Flips: 0 mismatches over 2000 random point sources (equator and meridian).
* Batched Chamfer equals the old loop (3.54061 vs 3.54061).
* Matched MAPE: perfect-but-swapped predictions → 0%.
* Packed dataset returns identical samples to the per-file dataset.
