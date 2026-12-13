"""
Exact first-passage (hitting) density of a point source on an absorbing sphere.

Setup: receiver = perfectly absorbing sphere of radius r at the origin, free
diffusion with coefficient D, one molecule released at t = 0 from x0 = d * a
(|a| = 1, d > r).

Joint density of the absorption direction u (per steradian) and absorption
time t (per second):

    h(u, t | d, a) = sum_l (2l+1)/(4 pi) * j_l(t; d) * P_l(a . u)

with the Laplace transform of the radial mode

    j_l^(s; d) = k_l(q d) / k_l(q r),        q = sqrt(s / D),

where k_l is the modified spherical Bessel function of the second kind.
(Derived from the Green's function of D lap c - s c = -delta(x - x0) with
c = 0 on |x| = r; l = 0 gives the textbook result
j_0(t) = (r/d) (d-r) / sqrt(4 pi D t^3) exp(-(d-r)^2 / (4 D t)),
and s -> 0 gives the exterior Poisson kernel sum (2l+1)/(4 pi) (r/d)^(l+1) P_l.)

Time is handled through the cumulative modes C_l(t) = L^-1[j_l^(s) / s](t),
inverted numerically with the fixed-Talbot method (Abate & Valko 2004).
"""
import numpy as np
from scipy.special import eval_legendre

D_DEFAULT = 79.4   # um^2 / s
R_DEFAULT = 5.0    # um


def _log_k_ratio(qd, qr, L):
    """log(k_l(qd) / k_l(qr)) for l = 0..L, complex q, stable forward recurrence.

    k_0(x) ~ e^-x / x, k_1/k_0 = 1 + 1/x, rho_{l+1} = 1/rho_l + (2l+1)/x
    where rho_l = k_l / k_{l-1}. Normalisation constants cancel in the ratio.
    """
    out = np.empty((L + 1,) + np.shape(qd), dtype=complex)
    lk_d = -qd - np.log(qd)
    lk_r = -qr - np.log(qr)
    out[0] = lk_d - lk_r
    rho_d = 1.0 + 1.0 / qd
    rho_r = 1.0 + 1.0 / qr
    for l in range(1, L + 1):
        lk_d = lk_d + np.log(rho_d)
        lk_r = lk_r + np.log(rho_r)
        out[l] = lk_d - lk_r
        rho_d = 1.0 / rho_d + (2 * l + 1) / qd
        rho_r = 1.0 / rho_r + (2 * l + 1) / qr
    return out


def cumulative_modes(d, t, L, D=D_DEFAULT, r=R_DEFAULT, M=32):
    """C_l(t; d) = P(absorbed by time t, Legendre mode l), shape [L+1, len(t)].

    C_0(t) is the hitting probability F_hit(t, d) = (r/d) erfc((d-r)/sqrt(4Dt)).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.zeros((L + 1, len(t)))
    pos = t > 0
    tt = t[pos]
    # fixed Talbot contour
    k = np.arange(1, M)
    theta = k * np.pi / M
    cot = 1.0 / np.tan(theta)
    rr = 2.0 * M / (5.0 * tt)                               # [nt]
    s = rr[None, :] * (theta * (cot + 1j))[:, None]          # [M-1, nt]
    sigma = theta + (theta * cot - 1.0) * cot                # [M-1]
    s0 = rr.astype(complex)                                  # real node, [nt]

    def F(s_):
        q = np.sqrt(s_ / D)
        return np.exp(_log_k_ratio(q * d, q * r, L)) / s_   # [L+1, ...]

    F0 = F(s0)                                              # [L+1, nt]
    Fk = F(s)                                               # [L+1, M-1, nt]
    term0 = 0.5 * F0 * np.exp(s0 * tt)
    termk = np.exp(tt[None, :] * s) * Fk * (1.0 + 1j * sigma)[:, None]
    val = (rr / M) * (term0 + termk.sum(axis=1)).real
    out[:, pos] = val
    return out


class LegendreGrid:
    """Legendre polynomials and their theta-derivatives on a polar-angle grid."""

    def __init__(self, L, theta):
        self.L = L
        self.theta = np.asarray(theta, dtype=float)
        z = np.cos(self.theta)
        st = np.sin(self.theta)
        P = np.empty((L + 1, len(z)))
        for l in range(L + 1):
            P[l] = eval_legendre(l, z)
        # dP_l/dz by P'_{l+1} = P'_{l-1} + (2l+1) P_l
        dP = np.zeros_like(P)
        if L >= 1:
            dP[1] = 1.0
        for l in range(1, L):
            dP[l + 1] = dP[l - 1] + (2 * l + 1) * P[l]
        self.P = P
        self.dP_dtheta = -st[None, :] * dP     # d/dtheta P_l(cos theta)
        self.w = (2 * np.arange(L + 1) + 1) / (4 * np.pi)


def binned_density(d, t_edges, grid, D=D_DEFAULT, r=R_DEFAULT, M=32):
    """Per-bin angular densities around the Tx axis.

    Returns
      h      [B, Z]  probability per steradian of being absorbed in time bin b
                     at polar angle theta (angle between hit direction and Tx)
      dh_dth [B, Z]  d h / d theta
      F      float   P(absorbed by t_edges[-1])
    """
    C = cumulative_modes(d, t_edges, grid.L, D=D, r=r, M=M)   # [L+1, B+1]
    dC = np.diff(C, axis=1).T * grid.w[None, :]                # [B, L+1]
    h = dC @ grid.P
    dh = dC @ grid.dP_dtheta
    return h, dh, C[0, -1]


def default_time_edges(T=1.0, t_min=1e-5, per_decade=12):
    n = int(round(np.log10(T / t_min) * per_decade))
    return np.concatenate([[0.0], np.geomspace(t_min, T, n + 1)])


def default_theta_grid(n_fine=1500, n_coarse=1500, split=0.35):
    return np.unique(np.concatenate([np.linspace(0.0, split, n_fine),
                                     np.linspace(split, np.pi, n_coarse)]))
