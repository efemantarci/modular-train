"""
Cramér-Rao bound for TWO transmitters with UNLABELED hits (the real problem),
evaluated scene by scene on the 2-Tx uniform_test set.

Information = COUNT part + SHAPE part.

* Count part: as if the number of hits from each Tx were known,
  I_dd^count = N F'(d)^2 / (F (1 - F)). Revealing the counts can only add
  information, so this keeps the result a lower bound.
* Shape part: the n = N (F1 + F2) hits are a two-component mixture
      p(x) = (h1(x) + h2(x)) / (F1 + F2),        x = (direction, time bin),
  with the mixture weights held fixed. Fisher information n E_p[s s^T] with
      s = grad p / p,  estimated by Monte Carlo (samples drawn from p).
  The overlap of h1 and h2 is what makes this smaller than the labeled case.

Parameters per Tx: two tangent angles of the direction and the distance.
Output: per-Tx bound on the angle error and on the relative position error
(MAPE), compared with the labeled bound and with the trained models.
"""
import argparse
import ast
import json
import os
import time

import numpy as np
import pandas as pd

from hitting_density import LegendreGrid, binned_density, default_theta_grid, default_time_edges

N = 10000
T = 1.0
D_GRID = np.round(np.arange(5.25, 15.10 + 1e-9, 0.05), 4)
DELTA = 0.05


def precompute(path):
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    grid = LegendreGrid(400, default_theta_grid())
    te = default_time_edges(T)
    H, DTH, F = [], [], []
    t0 = time.time()
    for i, d in enumerate(D_GRID):
        h, dth, f = binned_density(d, te, grid)
        H.append(h.astype(np.float32)); DTH.append(dth.astype(np.float32)); F.append(f)
        if i % 20 == 0:
            print(f"  precompute d={d:.2f} ({time.time() - t0:.0f}s)", flush=True)
    out = dict(H=np.stack(H), DTH=np.stack(DTH), F=np.array(F), theta=grid.theta, t_edges=te)
    np.savez(path, **out)
    return out


class Bank:
    def __init__(self, pre):
        # Talbot inversion leaves ~1e-11 negative noise where the density is ~0
        self.H = np.maximum(pre["H"].astype(np.float64), 0.0)
        self.DTH = pre["DTH"].astype(np.float64)
        self.F = pre["F"]
        self.th = pre["theta"]
        s = np.sin(self.th)
        self.cell = self.H * 2 * np.pi * s[None, None, :]
        # cumulative over theta per (d, bin) for sampling
        inc = (self.cell[:, :, 1:] + self.cell[:, :, :-1]) / 2 * np.diff(self.th)
        self.cum = np.concatenate([np.zeros(inc.shape[:2] + (1,)), np.cumsum(inc, axis=2)], axis=2)
        self.mass = self.cum[:, :, -1]                           # [nd, B]
        th = self.th

        # labeled (single-Tx) information per grid distance, for comparison
        self.I_aa = np.zeros(len(D_GRID)); self.I_dd = np.zeros(len(D_GRID))
        for g in range(1, len(D_GRID) - 1):
            h = self.H[g]; ok = h > 1e-12 * h.max(); hh = np.where(ok, h, 1)
            dd = (self.H[g + 1] - self.H[g - 1]) / (2 * DELTA)
            self.I_aa[g] = N * np.pi * np.trapezoid(np.where(ok, self.DTH[g] ** 2 / hh, 0) * s, th, axis=1).sum()
            dF = (self.F[g + 1] - self.F[g - 1]) / (2 * DELTA)
            self.I_dd[g] = (N * 2 * np.pi * np.trapezoid(np.where(ok, dd ** 2 / hh, 0) * s, th, axis=1).sum()
                            + N * dF ** 2 / (1 - self.F[g]))

    def gidx(self, d):
        return int(np.clip(np.rint((d - D_GRID[0]) / 0.05), 1, len(D_GRID) - 2))

    def dF(self, g):
        return (self.F[g + 1] - self.F[g - 1]) / (2 * DELTA)

    def sample(self, g, a, n, rng):
        p = self.mass[g] / self.mass[g].sum()
        b = rng.choice(len(p), size=n, p=p)
        u01 = rng.random(n) * self.mass[g, b]
        theta = np.empty(n)
        for bb in np.unique(b):
            m = b == bb
            theta[m] = np.interp(u01[m], self.cum[g, bb], self.th)
        phi = rng.random(n) * 2 * np.pi
        e1, e2 = tangent_basis(a)
        u = (np.cos(theta)[:, None] * a + np.sin(theta)[:, None] *
             (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
        return u, b

    def evaluate(self, g, a, u, b):
        """h, dh/dalpha (2 tangent axes), dh/dd at the samples, for Tx (grid g, dir a)."""
        cos = np.clip(u @ a, -1, 1)
        theta = np.arccos(cos)
        sin = np.sqrt(np.maximum(1 - cos ** 2, 0))
        idx = np.clip(np.searchsorted(self.th, theta), 1, len(self.th) - 1)
        w = (theta - self.th[idx - 1]) / (self.th[idx] - self.th[idx - 1])
        lerp = lambda A: A[b, idx - 1] * (1 - w) + A[b, idx] * w
        h = lerp(self.H[g])
        dth = lerp(self.DTH[g])
        dd = (lerp(self.H[g + 1]) - lerp(self.H[g - 1])) / (2 * DELTA)
        e1, e2 = tangent_basis(a)
        inv_sin = 1.0 / np.maximum(sin, 1e-9)
        # rotating a towards e changes cos(theta) by e.u ; dh/dz = -dh/dtheta / sin(theta)
        da1 = -dth * (u @ e1) * inv_sin
        da2 = -dth * (u @ e2) * inv_sin
        return h, da1, da2, dd


def tangent_basis(a):
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return e1, e2


def scene_bound(bank, centers, rng, n_mc=40000, z_gauss=None):
    d = np.linalg.norm(centers, axis=1)
    a = centers / d[:, None]
    g = [bank.gidx(x) for x in d]
    F = np.array([bank.F[x] for x in g]); dF = np.array([bank.dF(x) for x in g])
    w = F / F.sum()
    n_k = rng.multinomial(n_mc, w)
    U, B = [], []
    for k in range(2):
        u, b = bank.sample(g[k], a[k], n_k[k], rng); U.append(u); B.append(b)
    U = np.concatenate(U); B = np.concatenate(B)
    ev = [bank.evaluate(g[k], a[k], U, B) for k in range(2)]
    hsum = ev[0][0] + ev[1][0]
    S = np.zeros((len(U), 6))
    for k in range(2):
        h, da1, da2, dd = ev[k]
        S[:, 3 * k + 0] = da1
        S[:, 3 * k + 1] = da2
        S[:, 3 * k + 2] = dd - h * dF[k] / F[k]        # weights held fixed
    S /= hsum[:, None]
    n_hits = N * F.sum()
    FIM = n_hits * (S.T @ S) / len(S)
    for k in range(2):
        FIM[3 * k + 2, 3 * k + 2] += N * dF[k] ** 2 / (F[k] * (1 - F[k]))
    try:
        C = np.linalg.inv(FIM)
    except np.linalg.LinAlgError:
        return None
    out = []
    for k in range(2):
        blk = C[3 * k:3 * k + 3, 3 * k:3 * k + 3].copy()
        scale = np.array([1, 1, 1 / d[k]])
        blk = blk * np.outer(scale, scale)
        ev_, V = np.linalg.eigh(blk)
        if ev_.min() <= 0:
            out.append(dict(mape=np.inf, angle=np.inf)); continue
        Lc = V * np.sqrt(ev_)
        Z = z_gauss @ Lc.T
        lab_ang = 1 / np.sqrt(bank.I_aa[g[k]]); lab_d = 1 / np.sqrt(bank.I_dd[g[k]]) / d[k]
        Zl = z_gauss * np.array([lab_ang, lab_ang, lab_d])
        out.append(dict(d=d[k],
                        mape=100 * np.linalg.norm(Z, axis=1).mean(),
                        angle=np.degrees(np.linalg.norm(Z[:, :2], axis=1).mean()),
                        dist=100 * np.abs(Z[:, 2]).mean(),
                        mape_labeled=100 * np.linalg.norm(Zl, axis=1).mean(),
                        angle_labeled=np.degrees(np.linalg.norm(Zl[:, :2], axis=1).mean())))
    sep = np.degrees(np.arccos(np.clip(a[0] @ a[1], -1, 1)))
    for o in out:
        o["sep_deg"] = sep
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/user/nanonetworking/multitx-cluster-guided/dataset/config.csv")
    ap.add_argument("--scenes", default="", help="csv with file_index column (split=='test'); default all")
    ap.add_argument("--max_scenes", type=int, default=0)
    ap.add_argument("--n_mc", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="density_bank.npz")
    ap.add_argument("--out", default="crb_per_tx.csv")
    args = ap.parse_args()

    cfg = pd.read_csv(args.config)
    ids = np.arange(len(cfg))
    if args.scenes:
        sp = pd.read_csv(args.scenes)
        ids = np.sort(sp.loc[sp["split"] == "test", "file_index"].astype(int).values)
    if args.max_scenes:
        ids = ids[:args.max_scenes]
    bank = Bank(precompute(args.cache))
    rng = np.random.default_rng(args.seed)
    z_gauss = np.random.default_rng(123).standard_normal((4000, 3))
    rows = []
    t0 = time.time()
    for j, i in enumerate(ids):
        centers = np.array(ast.literal_eval(cfg.tx_centers[i]), dtype=float)
        res = scene_bound(bank, centers, rng, n_mc=args.n_mc, z_gauss=z_gauss)
        for k, r in enumerate(res or []):
            rows.append(dict(scene=int(i), tx=k, **r))
        if j % 200 == 0:
            print(f"  {j}/{len(ids)} scenes ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    fin = df[np.isfinite(df.mape)]
    print(f"\nscenes {len(ids)}, Tx {len(df)} (non-finite bound: {len(df) - len(fin)})")
    for col in ["mape", "angle", "dist", "mape_labeled", "angle_labeled"]:
        print(f"  {col:14s} mean {fin[col].mean():7.3f}  median {fin[col].median():7.3f}  "
              f"p90 {fin[col].quantile(.9):7.3f}")


if __name__ == "__main__":
    main()
