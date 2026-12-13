"""MLE check that near/far Tx pairs in (almost) the same direction are separable.

usage: python nearfar_mle.py --cache density_bank.npz [--n 25]
"""
import argparse
import time

import numpy as np

from crb_mixture import Bank, precompute
from mle import fit, sample_scene, score
from counterexample import rotate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=25)
    args = ap.parse_args()
    bank = Bank(precompute(args.cache))
    rng = np.random.default_rng(11)
    a = np.array([0.0, 0.0, 1.0])
    for d1, d2, s in [(8, 12, 1.0), (9, 11, 1.0), (6, 14, 0.5)]:
        T = np.array([d1 * a, d2 * rotate(a, s)])
        errs, t0 = [], time.time()
        for _ in range(args.n):
            u, b = sample_scene(bank, T, rng)
            est, _ = fit(bank, u, b)
            m, _, _ = score(est, T)
            errs.append(np.mean(m))
        errs = np.array(errs)
        print(f"{d1}&{d2} um, {s} deg: MLE mean MAPE {errs.mean():.2f} ± {errs.std() / np.sqrt(len(errs)):.2f}"
              f"  median {np.median(errs):.2f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
