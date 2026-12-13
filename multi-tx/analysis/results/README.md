# Saved results (CSV)

| File | What |
|---|---|
| `crb_test2000.csv` | Cramér–Rao bound per Tx on the paper's 2000 test scenes (unlabeled 2-Tx and labeled), angle, distance, separation. |
| `crb_vs_detr_2000.csv` | Same, joined with DETR run k1nz7ccj per-Tx errors (W&B test output). |
| `crb_test100.csv`, `crb_test100_b.csv` | 100-scene bound runs used for the Monte Carlo noise check. |
| `bayes_try.csv`, `bayes_r1.csv`, `bayes_r2.csv` | Bayes-risk runs (`bayes_risk.py`) on 125 random test scenes: posterior expected loss, Bayes estimate, MLE. |
| `bayes_c3.csv`, `bayes_c3_with_crb.csv` | Bayes-risk run on 50 scenes with separation < 20°, with the bound for each. |
| `mle_synth400.csv` | Physics MLE on 400 synthetic scenes (`mle.py --synthetic 400`). |
| `mle_raw10.csv`, `crb_raw10.csv` | MLE and bound on the 10 raw simulator scenes. |
| `pair_sweep.csv` | 2-Tx bound vs separation for distance pairs 10/10, 9/11, 8/12, 6/14 µm (`separation.py`). |
