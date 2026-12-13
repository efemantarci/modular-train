"""
Why no method can return the exact Tx position: a two-point counterexample.

Even if the Tx is known to be at one of only TWO points, A or B, the data do not
always say which. Every hit pattern that A can produce, B can produce too; only
the probabilities differ. The best possible decision (likelihood ratio,
Neyman-Pearson) still picks the wrong point with probability Phi(-delta / 2 sigma).
Pinning down a point among infinitely many is then impossible.

(a) hit count alone, A = 10.0 um, B = 10.1 um     (exact binomial pmf)
(b) all data (direction + time + count), A and B 0.5 deg apart at d = 10 um
    (log-likelihood ratio over repeated simulated experiments)
(c) error rate of the best possible decision vs the angle between A and B
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, norm

from crb_mixture import Bank, precompute, tangent_basis, N

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def llr_runs(bank, g, a, others, n_exp, rng):
    """Under Tx at a: LLR(a vs each b in others) for n_exp experiments."""
    F = bank.F[g]
    out = np.zeros((n_exp, len(others)))
    for i in range(n_exp):
        n = rng.binomial(N, F)
        u, b = bank.sample(g, a, n, rng)
        la = np.log(np.maximum(bank.evaluate(g, a, u, b)[0], 1e-300))
        for j, o in enumerate(others):
            out[i, j] = (la - np.log(np.maximum(bank.evaluate(g, o, u, b)[0], 1e-300))).sum()
    return out


def rotate(a, deg):
    e1, e2 = tangent_basis(a)
    t = np.radians(deg)
    v = np.cos(t) * a + np.sin(t) * e1
    return v / np.linalg.norm(v)


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n_exp", type=int, default=2000)
    ap.add_argument("--out", default="figures/counterexample.png")
    args = ap.parse_args()
    bank = Bank(precompute(args.cache))
    rng = np.random.default_rng(0)

    # ---- (a) count only ---------------------------------------------------
    gA, gB = bank.gidx(10.0), bank.gidx(10.1)
    FA, FB = bank.F[gA], bank.F[gB]
    n = np.arange(3200, 3700)
    pA, pB = binom.pmf(n, N, FA), binom.pmf(n, N, FB)
    thr = n[np.argmin(np.abs(np.log(pA) - np.log(pB)))]
    err_a = 0.5 * (binom.cdf(thr - 1, N, FA) + binom.sf(thr - 1, N, FB))

    # ---- (b), (c) all data, angular offsets --------------------------------
    a = np.array([0.0, 0.0, 1.0])
    offs = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    others = [rotate(a, o) for o in offs]
    L_A = llr_runs(bank, gA, a, others, args.n_exp, rng)          # data from A
    b05 = others[2]
    L_B = -llr_runs(bank, gA, b05, [a], args.n_exp, rng)[:, 0]    # data from B, LLR(A vs B)
    l_a = L_A[:, 2]
    err_b = 0.5 * ((l_a < 0).mean() + (L_B > 0).mean())
    err_c = (L_A < 0).mean(axis=0)                                # = error under B by symmetry
    se_c = np.sqrt(err_c * (1 - err_c) / args.n_exp)
    sig = np.degrees(1 / np.sqrt(bank.I_aa[gA]))                  # per-axis angle sigma (deg)

    # ---- figure ------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9))
    plt.rcParams["font.family"] = "DejaVu Sans"

    ax = axs[0]; style(ax)
    ax.fill_between(n, pA, color=BLUE, alpha=0.18, lw=0)
    ax.fill_between(n, pB, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(n, pA, color=BLUE, lw=2, label="A: Tx 10.0 µm uzakta")
    ax.plot(n, pB, color=ORANGE, lw=2, label="B: Tx 10.1 µm uzakta")
    ax.axvline(thr, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.annotate(f"{thr} molekül:\nA ve B'de\naynı olasılık", xy=(thr, binom.pmf(thr, N, FA)),
                xytext=(3215, pA.max() * 0.62), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Yakalanan molekül sayısı (10 000 molekülden)", color=INK, fontsize=10)
    ax.set_ylabel("Olasılık", color=INK, fontsize=10)
    ax.set_title(f"(a) Sadece sayım: 10.0 mı 10.1 µm mi?\nEn iyi karar bile %{100 * err_a:.0f} yanlış",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xlim(n[0], n[-1]); ax.set_ylim(0, pA.max() * 1.12); ax.set_yticks([])

    ax = axs[1]; style(ax)
    lo, hi = np.percentile(np.r_[l_a, L_B], [0.2, 99.8])
    bins = np.linspace(lo, hi, 60)
    ax.hist(l_a, bins=bins, color=BLUE, alpha=0.30, lw=0)
    ax.hist(L_B, bins=bins, color=ORANGE, alpha=0.30, lw=0)
    ax.hist(l_a, bins=bins, histtype="step", color=BLUE, lw=1.6, label="Gerçek konum A")
    ax.hist(L_B, bins=bins, histtype="step", color=ORANGE, lw=1.6, label="Gerçek konum B")
    ax.axvline(0, color=INK, lw=1.2)
    ymax = ax.get_ylim()[1] * 1.32
    ax.set_ylim(0, ymax)
    ax.text(0.03 * (hi - lo), ymax * 0.97, "veri A'yı\ngösteriyor →", fontsize=9, color=INK2, va="top")
    ax.text(-0.03 * (hi - lo), ymax * 0.97, "← veri B'yi\ngösteriyor", fontsize=9, color=INK2, va="top", ha="right")
    ax.set_xlabel("log[ P(veri | A) / P(veri | B) ]  (tüm isabetler: yön + zaman + sayım)", color=INK, fontsize=10)
    ax.set_ylabel(f"Deney sayısı (her konum için {args.n_exp})", color=INK, fontsize=10)
    ax.set_title(f"(b) Tüm veri, A ile B arasında 0.5° (0.09 µm) fark\n"
                 f"En iyi olası yöntem %{100 * err_b:.0f} yanlış konumu seçiyor",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.84))

    ax = axs[2]; style(ax)
    xs = np.linspace(0, 3.2, 200)
    ax.plot(xs, 100 * norm.cdf(-xs / (2 * sig)), color=INK2, lw=2, label="Teori  Φ(−δ / 2σ)")
    ax.errorbar(offs, 100 * err_c, yerr=200 * se_c, fmt="o", ms=7, color=BLUE,
                mec="white", mew=1.5, ecolor=BLUE, elinewidth=1.2, label="Simülasyon")
    for o, e in zip(offs, err_c):
        if o in (0.5, 1.0, 2.0):
            ax.annotate(f"%{100 * e:.0f}", (o, 100 * e), xytext=(8, 6), textcoords="offset points",
                        fontsize=9, color=INK)
    ax.set_xlim(0, 3.2); ax.set_ylim(0, 52)
    ax.set_xlabel("A ile B arasındaki açı (derece)   [d = 10 µm, 1° ≈ 0.17 µm]", color=INK, fontsize=10)
    ax.set_ylabel("En iyi olası yöntemin hata oranı (%)", color=INK, fontsize=10)
    ax.set_title("(c) İki aday konum ne kadar yakınsa\no kadar ayırt edilemez", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9)

    fig.text(0.01, 0.005,
             "Tek Tx, isabetlerin hangi Tx'ten geldiği biliniyor (en kolay durum), N = 10 000, T = 1 s, D = 79.4 µm²/s, r = 5 µm. "
             "(a) kesin binom dağılımı; (b), (c) kesin difüzyon modelinden simüle edilmiş deneyler. "
             f"σ = {sig:.2f}° (Cramér–Rao, eksen başına).",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=200)
    print(f"count-only error {err_a:.3f} (threshold n={thr}); all-data 0.5deg error {err_b:.3f}; sigma {sig:.3f} deg")
    for o, e, s in zip(offs, err_c, se_c):
        print(f"  {o:4.2f} deg  sim {100 * e:5.1f}% ± {100 * s:.1f}   theory {100 * norm.cdf(-o / (2 * sig)):5.1f}%")


if __name__ == "__main__":
    main()
