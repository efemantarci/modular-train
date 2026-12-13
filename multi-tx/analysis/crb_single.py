"""
Cramér-Rao bound for ONE transmitter whose hits are known (labeled data).

Per molecule the outcome is either 'not absorbed by T' or (direction u, time bin b)
with probability h_b(a.u | d) per steradian. With N molecules (binomial point
process) the Fisher information is

  I = N [ sum_b  int (grad h_b)(grad h_b)^T / h_b dOmega  +  (grad F)(grad F)^T / (1 - F) ]

Parameters: distance d and the direction a (2 tangent angles). By axial symmetry
the information matrix is diagonal:

  I_aa (per tangent axis) = N pi  sum_b int_0^pi (d h_b/d theta)^2 / h_b  sin(theta) dtheta
  I_dd                    = N 2pi sum_b int_0^pi (d h_b/d d)^2     / h_b  sin(theta) dtheta + N F'^2/(1-F)

It splits exactly into a COUNT part N F'^2 / (F (1-F)) and a SHAPE part
(where/when the hits land, given how many there are).

Also evaluated for comparison:
  * the two simple estimators used in practice (mean hit direction, count inversion);
  * the input representation of the DETR: HEALPix nside=8 pixels x 20 time bins on [0, 0.5 s].
"""
import numpy as np
import healpy as hp
from hitting_density import (LegendreGrid, binned_density, cumulative_modes,
                             default_time_edges, default_theta_grid)

N = 10000
T = 1.0


def info_single(d, grid, t_edges, delta=0.01):
    h, dth, F = binned_density(d, t_edges, grid)
    hp_, _, Fp = binned_density(d + delta, t_edges, grid)
    hm, _, Fm = binned_density(d - delta, t_edges, grid)
    dd = (hp_ - hm) / (2 * delta)
    dF = (Fp - Fm) / (2 * delta)
    th = grid.theta
    s = np.sin(th)
    ok = h > 1e-12 * h.max()
    hh = np.where(ok, h, 1.0)
    I_aa = N * np.pi * np.trapezoid(np.where(ok, dth ** 2 / hh, 0.0) * s, th, axis=1).sum()
    I_dd_shape_plus_count_poisson = N * 2 * np.pi * np.trapezoid(np.where(ok, dd ** 2 / hh, 0.0) * s, th, axis=1).sum()
    I_dd = I_dd_shape_plus_count_poisson + N * dF ** 2 / (1 - F)
    I_count = N * dF ** 2 / (F * (1 - F))
    return dict(F=F, dF=dF, I_aa=I_aa, I_dd=I_dd, I_count=I_count, h=h, dth=dth)


def expected_mape(sig_rel_d, sig_ang, n=200000, seed=0):
    """E || (delta_d/d, theta_x, theta_y) ||  in percent (small-angle)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 3)) * np.array([sig_rel_d, sig_ang, sig_ang])
    return 100 * np.linalg.norm(z, axis=1).mean()


def healpix_info(d, grid, nside=8, n_tbins=20, t_max=0.5, sub=16, delta=1e-3):
    """Labeled FIM when only (HEALPix pixel, time bin < t_max) counts are observed."""
    t_edges = np.linspace(0.0, t_max, n_tbins + 1)
    h, _, F_tmax = binned_density(d, t_edges, grid)
    nsub = nside * sub
    npix_sub = hp.nside2npix(nsub)
    vec = np.array(hp.pix2vec(nsub, np.arange(npix_sub), nest=True)).T
    parent = np.arange(npix_sub) // (sub * sub)
    omega = 4 * np.pi / npix_sub
    th = grid.theta

    def cell_probs(a, dist):
        hh, _, F = binned_density(dist, t_edges, grid) if dist != d else (h, None, F_tmax)
        ang = np.arccos(np.clip(vec @ a, -1, 1))
        P = np.empty((n_tbins, hp.nside2npix(nside)))
        for b in range(n_tbins):
            vals = np.interp(ang, th, hh[b]) * omega
            P[b] = np.bincount(parent, weights=vals, minlength=hp.nside2npix(nside))
        return P

    rng = np.random.default_rng(1)
    infos = []
    for _ in range(3):   # a few random orientations relative to the pixel grid
        a = rng.standard_normal(3); a /= np.linalg.norm(a)
        e1 = np.cross(a, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
        P0 = cell_probs(a, d)
        rot = lambda e, x: np.cos(x) * a + np.sin(x) * e
        dPa = (cell_probs(rot(e1, delta), d) - cell_probs(rot(e1, -delta), d)) / (2 * delta)
        dPb = (cell_probs(rot(e2, delta), d) - cell_probs(rot(e2, -delta), d)) / (2 * delta)
        dPd = (cell_probs(a, d + 0.01) - cell_probs(a, d - 0.01)) / 0.02
        G = np.stack([dPa.ravel(), dPb.ravel(), dPd.ravel()])
        ok = P0.ravel() > 1e-14
        I = N * (G[:, ok] / P0.ravel()[ok]) @ G[:, ok].T
        # unobserved = not absorbed by t_max: its probability also depends on d
        Pu = 1 - P0.sum()
        gu = -G.sum(axis=1)
        I += N * np.outer(gu, gu) / Pu
        infos.append(np.linalg.inv(I))
    C = np.mean(infos, axis=0)
    return np.sqrt((C[0, 0] + C[1, 1]) / 2), np.sqrt(C[2, 2])


if __name__ == "__main__":
    grid = LegendreGrid(400, default_theta_grid())
    te = default_time_edges(T)
    te_fine = default_time_edges(T, per_decade=24)
    te_none = np.array([0.0, T])
    print(f"{'d':>5} {'F':>6} | {'CRB angle':>9} {'(no time)':>9} {'mean-dir':>9} | "
          f"{'CRB dist':>8} {'count-only':>10} | {'CRB MAPE':>8} {'naive MAPE':>10}")
    for d in [5.3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]:
        r = info_single(d, grid, te)
        r_f = info_single(d, grid, te_fine)
        r_0 = info_single(d, grid, te_none)
        assert abs(r_f["I_aa"] / r["I_aa"] - 1) < 0.02, "time binning not converged"
        sig_a = 1 / np.sqrt(r["I_aa"])                  # rad, per tangent axis
        sig_a0 = 1 / np.sqrt(r_0["I_aa"])
        sig_d = 1 / np.sqrt(r["I_dd"])
        sig_dc = 1 / np.sqrt(r["I_count"])
        # mean-of-unit-vectors estimator: var per axis = E[1-z^2]/2 / (n E[z]^2)
        h0 = r_0["h"][0]; th = grid.theta; s = np.sin(th)
        m = 2 * np.pi * h0 * s; m = m / np.trapezoid(m, th)
        Ez = np.trapezoid(m * np.cos(th), th); E1z2 = np.trapezoid(m * np.sin(th) ** 2, th)
        sig_mean = np.sqrt(E1z2 / 2 / (N * r["F"] * Ez ** 2))
        rayl = np.sqrt(np.pi / 2)                          # E|theta| = sigma sqrt(pi/2)
        print(f"{d:5.1f} {r['F']:6.3f} | {np.degrees(sig_a)*rayl:8.3f}° {np.degrees(sig_a0)*rayl:8.3f}° {np.degrees(sig_mean)*rayl:8.3f}° | "
              f"{100*sig_d/d*np.sqrt(2/np.pi):7.3f}% {100*sig_dc/d*np.sqrt(2/np.pi):9.3f}% | "
              f"{expected_mape(sig_d/d, sig_a):7.3f}% {expected_mape(sig_dc/d, sig_mean):9.3f}%")
    print("\n(angles: mean absolute angle error; distance: mean |delta d|/d; MAPE: mean position error / distance)")
    print("\nDETR input (HEALPix nside=8 x 20 bins on [0,0.5 s]), labeled:")
    for d in [6, 10, 14]:
        sa, sd = healpix_info(d, grid)
        r = info_single(d, grid, te)
        print(f"  d={d:4.1f}: angle {np.degrees(sa)*np.sqrt(np.pi/2):.3f}° (exact data {np.degrees(1/np.sqrt(r['I_aa']))*np.sqrt(np.pi/2):.3f}°), "
              f"distance {100*sd/d*np.sqrt(2/np.pi):.3f}% (exact {100/np.sqrt(r['I_dd'])/d*np.sqrt(2/np.pi):.3f}%)")
