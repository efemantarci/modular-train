"""
Minimum achievable error for ANY estimator (biased ones such as neural nets
included): the Bayes risk under the dataset's own prior.

  prior:      d ~ U[5.3, 15] um, directions uniform on the sphere (as in config.csv)
  likelihood: exact model of unlabeled hits from two binomial point processes
  loss:       relative position error ||x_hat - x|| / ||x||  (MAPE), per Tx

For each scene the posterior is sampled by importance sampling (multivariate-t
proposal centred at the MLE with the inverse Fisher information as scale).
The Bayes-optimal estimate for the loss is the posterior weighted geometric
median, and its posterior expected loss averaged over scenes estimates the
Bayes risk = the smallest average error any method can have on this prior.

Likelihood of the unlabeled hits X (n hits):
  log L = sum_i log[(h1 + h2)(x_i) / (F1 + F2)]                      (mixture shape)
        + log N(n; N(F1+F2), v1+v2)                                  (total count)
        + log E_{m ~ p_mix(m|X)}[ p_true(m|n) / Bin(m; n, w) ]       (composition)
where m = number of hits from Tx 1, v_k = N F_k (1-F_k), w = F1/(F1+F2).
The last term converts the i.i.d.-mixture model into the true model (fixed N
molecules per Tx); the expectation is a Gaussian integral.
"""
import argparse
import ast
import time

import numpy as np
import pandas as pd

from crb_mixture import Bank, D_GRID, precompute, tangent_basis, N
from mle import fit, sample_scene, score

D_LO, D_HI = 5.3, 15.0


def catmull_rom(f):
    f2, f3 = f * f, f * f * f
    return np.stack([-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0,
                     -1.5 * f3 + 2.0 * f2 + 0.5 * f, 0.5 * f3 - 0.5 * f2])


class ExactLikelihood:
    def __init__(self, bank, u, b):
        self.bank, self.u, self.b = bank, u, b
        self.th = bank.th
        self.n = len(u)

    def h_F(self, d, A):
        """h at all hits for K parameter sets: d [K], A [K,3] -> h [K, n], F [K]."""
        bank = self.bank
        x = (d - D_GRID[0]) / 0.05
        g = np.clip(np.floor(x).astype(int), 1, len(D_GRID) - 3)
        f = x - g
        W = catmull_rom(f)                                   # [4, K]
        cos = np.clip(A @ self.u.T, -1, 1)                   # [K, n]
        theta = np.arccos(cos)
        idx = np.clip(np.searchsorted(self.th, theta), 1, len(self.th) - 1)
        wt = (theta - self.th[idx - 1]) / (self.th[idx] - self.th[idx - 1])
        h = np.zeros_like(theta)
        F = np.zeros(len(d))
        for j in range(4):
            rows = g + j - 1                                 # [K]
            Hr = bank.H[rows]                                # [K, B, Z]
            bb = np.broadcast_to(self.b, theta.shape)
            kk = np.broadcast_to(np.arange(len(d))[:, None], theta.shape)
            val = Hr[kk, bb, idx - 1] * (1 - wt) + Hr[kk, bb, idx] * wt
            h += W[j][:, None] * val
            F += W[j] * bank.F[rows]
        return np.maximum(h, 1e-300), F

    def loglik(self, d1, A1, d2, A2):
        h1, F1 = self.h_F(d1, A1)
        h2, F2 = self.h_F(d2, A2)
        n = self.n
        Fs = F1 + F2
        ll = np.log(h1 + h2).sum(axis=1) - n * np.log(Fs)
        v1, v2 = N * F1 * (1 - F1), N * F2 * (1 - F2)
        ll += -0.5 * (n - N * Fs) ** 2 / (v1 + v2) - 0.5 * np.log(v1 + v2)
        # composition correction
        r = h1 / (h1 + h2)
        mu = r.sum(axis=1); s2 = (r * (1 - r)).sum(axis=1)
        w = F1 / Fs
        a = N * F1 + v1 / (v1 + v2) * (n - N * Fs); bvar = v1 * v2 / (v1 + v2)
        c = n * w; svar = n * w * (1 - w)
        P = 1 / s2 + 1 / bvar - 1 / svar
        B = mu / s2 + a / bvar - c / svar
        C = mu ** 2 / s2 + a ** 2 / bvar - c ** 2 / svar
        ll += 0.5 * np.log(svar / bvar) - 0.5 * np.log(s2 * P) + 0.5 * B ** 2 / P - 0.5 * C
        return ll


def fim_at(bank, centers, rng, n_mc=40000):
    """6x6 Fisher information (tangent angles + distance per Tx), see crb_mixture."""
    d = np.linalg.norm(centers, axis=1); a = centers / d[:, None]
    g = [bank.gidx(x) for x in d]
    F = np.array([bank.F[x] for x in g]); dF = np.array([bank.dF(x) for x in g])
    n_k = rng.multinomial(n_mc, F / F.sum())
    U, B = [], []
    for k in range(2):
        u, b = bank.sample(g[k], a[k], n_k[k], rng); U.append(u); B.append(b)
    U = np.concatenate(U); B = np.concatenate(B)
    ev = [bank.evaluate(g[k], a[k], U, B) for k in range(2)]
    S = np.zeros((len(U), 6))
    for k in range(2):
        h, da1, da2, dd = ev[k]
        S[:, 3 * k:3 * k + 3] = np.stack([da1, da2, dd - h * dF[k] / F[k]], 1)
    S /= (ev[0][0] + ev[1][0])[:, None]
    I = N * F.sum() * (S.T @ S) / len(S)
    for k in range(2):
        I[3 * k + 2, 3 * k + 2] += N * dF[k] ** 2 / (F[k] * (1 - F[k]))
    return I


def weighted_geomedian(X, w, scale):
    """argmin_y sum_i w_i ||y - X_i|| / scale_i  (Weiszfeld)."""
    ww = w / scale
    y = (ww[:, None] * X).sum(0) / ww.sum()
    for _ in range(100):
        dist = np.maximum(np.linalg.norm(X - y, axis=1), 1e-12)
        q = ww / dist
        y_new = (q[:, None] * X).sum(0) / q.sum()
        if np.linalg.norm(y_new - y) < 1e-10:
            break
        y = y_new
    return y


def posterior_scene(bank, u, b, rng, n_is=3000, nu=6.0, inflate=1.5):
    est, _ = fit(bank, u, b)                              # MLE (start of the proposal)
    d0 = np.clip(np.linalg.norm(est, axis=1), D_LO + 1e-3, D_HI - 1e-3)
    a0 = est / np.linalg.norm(est, axis=1, keepdims=True)
    I = fim_at(bank, d0[:, None] * a0, rng)
    Cq = inflate * np.linalg.inv(I)
    Lq = np.linalg.cholesky(Cq)
    z = rng.standard_normal((n_is, 6)); chi = rng.chisquare(nu, n_is) / nu
    eta = (z @ Lq.T) / np.sqrt(chi)[:, None]
    # log proposal density (multivariate t, up to a constant)
    maha = np.einsum("ij,jk,ik->i", eta, np.linalg.inv(Cq), eta)
    logq = -0.5 * (nu + 6) * np.log1p(maha / nu)
    A, Dd, logjac = [], [], np.zeros(n_is)
    for k in range(2):
        e1, e2 = tangent_basis(a0[k])
        v = a0[k] + eta[:, 3 * k, None] * e1 + eta[:, 3 * k + 1, None] * e2
        al2 = eta[:, 3 * k] ** 2 + eta[:, 3 * k + 1] ** 2
        logjac += -1.5 * np.log1p(al2)                    # uniform sphere in gnomonic coords
        A.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        Dd.append(d0[k] + eta[:, 3 * k + 2])
    inside = (Dd[0] > D_LO) & (Dd[0] < D_HI) & (Dd[1] > D_LO) & (Dd[1] < D_HI)
    L = ExactLikelihood(bank, u, b)
    ll = np.full(n_is, -np.inf)
    idx = np.where(inside)[0]
    for ch in np.array_split(idx, max(1, len(idx) // 150)):
        ll[ch] = L.loglik(Dd[0][ch], A[0][ch], Dd[1][ch], A[1][ch])
    logw = ll + logjac - logq
    logw -= logw[np.isfinite(logw)].max()
    w = np.exp(logw); w /= w.sum()
    ess = 1.0 / np.sum(w ** 2)
    out = []
    for k in range(2):
        X = Dd[k][:, None] * A[k]
        nrm = np.linalg.norm(X, axis=1)
        xb = weighted_geomedian(X[w > 0], w[w > 0], nrm[w > 0])
        exp_loss = 100 * np.sum(w * np.linalg.norm(X - xb, axis=1) / nrm)
        ab = (w[:, None] * A[k]).sum(0); ab /= np.linalg.norm(ab)
        exp_ang = np.degrees(np.sum(w * np.arccos(np.clip(A[k] @ ab, -1, 1))))
        out.append(dict(x_bayes=xb, exp_mape=exp_loss, exp_angle=exp_ang, a_bayes=ab))
    return est, out, ess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--config", default="/home/user/nanonetworking/multitx-cluster-guided/dataset/config.csv")
    ap.add_argument("--scenes", default="", help="split csv: use its test rows")
    ap.add_argument("--n_random", type=int, default=200)
    ap.add_argument("--n_close", type=int, default=0, help="extra scenes with separation < 20 deg")
    ap.add_argument("--n_is", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bayes_risk.csv")
    args = ap.parse_args()
    bank = Bank(precompute(args.cache))
    cfg = pd.read_csv(args.config)
    T = np.array([np.array(ast.literal_eval(s), float) for s in cfg.tx_centers])
    rng = np.random.default_rng(args.seed)
    ids = np.arange(len(cfg))
    if args.scenes:
        sp = pd.read_csv(args.scenes)
        ids = np.sort(sp.loc[sp["split"] == "test", "file_index"].astype(int).values)
    pick = [("random", i) for i in rng.choice(ids, size=min(args.n_random, len(ids)), replace=False)]
    if args.n_close:
        a = T / np.linalg.norm(T, axis=2, keepdims=True)
        sep = np.degrees(np.arccos(np.clip((a[:, 0] * a[:, 1]).sum(1), -1, 1)))
        close = np.where(sep < 20)[0]
        pick += [("close", i) for i in rng.choice(close, size=min(args.n_close, len(close)), replace=False)]
    rows = []
    t0 = time.time()
    for j, (group, i) in enumerate(pick):
        true = T[i]
        u, b = sample_scene(bank, true, rng)
        est, post, ess = posterior_scene(bank, u, b, rng, n_is=args.n_is)
        xb = np.array([p["x_bayes"] for p in post])
        m_b, a_b, c_b = score(xb, true)
        m_m, a_m, c_m = score(est, true)
        sep = np.degrees(np.arccos(np.clip(true[0] @ true[1] / np.linalg.norm(true[0]) / np.linalg.norm(true[1]), -1, 1)))
        for k in range(2):
            rows.append(dict(group=group, scene=int(i), sep=sep, ess=ess,
                             exp_mape=post[k]["exp_mape"], exp_angle=post[k]["exp_angle"],
                             bayes_mape=m_b[k], bayes_angle=a_b[k], mle_mape=m_m[k], mle_angle=a_m[k]))
        if j % 20 == 0:
            print(f"  {j}/{len(pick)} ({time.time() - t0:.0f}s) ess={ess:.0f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    for gname, g in df.groupby("group"):
        print(f"\n[{gname}] scenes {g.scene.nunique()}  median ESS {g.ess.median():.0f}")
        for c in ["exp_mape", "bayes_mape", "mle_mape", "exp_angle", "bayes_angle", "mle_angle"]:
            se = g[c].std() / np.sqrt(len(g))
            print(f"  {c:12s} mean {g[c].mean():6.3f} ± {se:.3f}   median {g[c].median():6.3f}")


if __name__ == "__main__":
    main()
