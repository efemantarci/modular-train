"""
Maximum-likelihood 2-Tx localization with the exact hitting density.

log L(theta) = sum_i log( [h(u_i, b_i | d1, a1) + h(u_i, b_i | d2, a2)] / (F1 + F2) )
             + log Normal( n ; N (F1 + F2), N [F1 (1-F1) + F2 (1-F2)] )

(u_i = hit direction, b_i = time bin; the second term is the total hit count.)
Initialised from K-means on the hit directions + count inversion, then
optimised with L-BFGS-B. No training data is used.

Run on the 10 raw scenes of the paper repo and on scenes sampled from the
exact model at the uniform_test positions.
"""
import argparse
import ast
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import erfc
from scipy.cluster.vq import kmeans2

from crb_mixture import Bank, D_GRID, precompute, N

R, DCOEF, T = 5.0, 79.4, 1.0


def F_hit(d):
    return (R / d) * erfc((d - R) / np.sqrt(4 * DCOEF * T))


def invert_count(n):
    dg = np.linspace(5.2501, 40, 20000)
    return float(np.interp(-n / N, -F_hit(dg), dg))


def sph(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


class Likelihood:
    def __init__(self, bank, u, b):
        self.bank, self.u, self.b = bank, u, b
        self.th = bank.th

    def h_at(self, d, a):
        bank = self.bank
        x = (d - D_GRID[0]) / 0.05
        g = int(np.clip(np.floor(x), 0, len(D_GRID) - 2))
        f = x - g
        theta = np.arccos(np.clip(self.u @ a, -1, 1))
        idx = np.clip(np.searchsorted(self.th, theta), 1, len(self.th) - 1)
        w = (theta - self.th[idx - 1]) / (self.th[idx] - self.th[idx - 1])
        def row(gg):
            A = bank.H[gg]
            return A[self.b, idx - 1] * (1 - w) + A[self.b, idx] * w
        h = row(g) * (1 - f) + row(g + 1) * f
        F = bank.F[g] * (1 - f) + bank.F[g + 1] * f
        return h, F

    def nll(self, p):
        t1, f1, d1, t2, f2, d2 = p
        h1, F1 = self.h_at(d1, sph(t1, f1))
        h2, F2 = self.h_at(d2, sph(t2, f2))
        n = len(self.u)
        # shape: hits are a mixture with density (h1 + h2) / (F1 + F2)
        ll = np.sum(np.log(np.maximum(h1 + h2, 1e-300))) - n * np.log(F1 + F2)
        # count: total hits ~ Bin(N, F1) + Bin(N, F2)
        mu = N * (F1 + F2); var = N * (F1 * (1 - F1) + F2 * (1 - F2))
        ll += -0.5 * (n - mu) ** 2 / var - 0.5 * np.log(var)
        return -ll


def fit(bank, u, b, rng=None):
    # init: K-means on directions, distance from cluster sizes
    _, lab = kmeans2(u, 2, minit="++", seed=0 if rng is None else rng)
    init = []
    for k in range(2):
        m = u[lab == k].mean(0); a = m / np.linalg.norm(m)
        init += [np.arccos(np.clip(a[2], -1, 1)), np.arctan2(a[1], a[0]),
                 np.clip(invert_count((lab == k).sum()), 5.3, 15.0)]
    L = Likelihood(bank, u, b)
    bounds = [(None, None), (None, None), (D_GRID[0] + 0.01, D_GRID[-1] - 0.06)] * 2
    best = None
    for start in [np.array(init)]:
        r = minimize(L.nll, start, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=500, eps=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    est = np.array([p[2] * sph(p[0], p[1]), p[5] * sph(p[3], p[4])])
    kme = np.array([init[2] * sph(init[0], init[1]), init[5] * sph(init[3], init[4])])
    return est, kme


def score(est, true):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    r, c = linear_sum_assignment(cdist(est, true))
    e, t = est[r], true[c]
    mape = np.linalg.norm(e - t, axis=1) / np.linalg.norm(t, axis=1) * 100
    ang = np.degrees(np.arccos(np.clip((e * t).sum(1) / np.linalg.norm(e, axis=1) / np.linalg.norm(t, axis=1), -1, 1)))
    return mape, ang, c


def sample_scene(bank, centers, rng):
    """Hits from the exact model: Binomial count per Tx, (direction, time bin) from h."""
    U, B = [], []
    for c in centers:
        d = np.linalg.norm(c); a = c / d
        g = bank.gidx(d)
        n = rng.binomial(N, bank.F[g])
        u, b = bank.sample(g, a, n, rng)
        U.append(u); B.append(b)
    return np.concatenate(U), np.concatenate(B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--raw_dir", default="/home/user/nanonetworking/multitx-cluster-guided/dataset")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--out", default="mle_results.csv")
    args = ap.parse_args()
    bank = Bank(precompute(args.cache))
    te = np.load(args.cache)["t_edges"]
    cfg = pd.read_csv(f"{args.raw_dir}/config.csv")
    rows = []
    t0 = time.time()
    if not args.synthetic:
        for i in range(10):
            h = pd.read_csv(f"{args.raw_dir}/{i}.csv")
            u = h[["x", "y", "z"]].values; u = u / np.linalg.norm(u, axis=1, keepdims=True)
            b = np.clip(np.searchsorted(te, h.time.values) - 1, 0, len(te) - 2)
            true = np.array(ast.literal_eval(cfg.tx_centers[i]), float)
            est, kme = fit(bank, u, b)
            for name, e in [("mle", est), ("kmeans", kme)]:
                m, a, c = score(e, true)
                for k in range(2):
                    rows.append(dict(scene=i, tx=int(c[k]), method=name, mape=m[k], angle=a[k]))
    else:
        rng = np.random.default_rng(0)
        ids = np.arange(len(cfg))
        if args.scenes:
            sp = pd.read_csv(args.scenes)
            ids = np.sort(sp.loc[sp["split"] == "test", "file_index"].astype(int).values)
        ids = ids[:args.synthetic]
        for j, i in enumerate(ids):
            true = np.array(ast.literal_eval(cfg.tx_centers[i]), float)
            u, b = sample_scene(bank, true, rng)
            est, kme = fit(bank, u, b)
            for name, e in [("mle", est), ("kmeans", kme)]:
                m, a, c = score(e, true)
                for k in range(2):
                    rows.append(dict(scene=int(i), tx=int(c[k]), method=name, mape=m[k], angle=a[k]))
            if j % 50 == 0:
                print(f"  {j}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby("method")[["mape", "angle"]].agg(["mean", "median"]).round(3))


if __name__ == "__main__":
    main()
