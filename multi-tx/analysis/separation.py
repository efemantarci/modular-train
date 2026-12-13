"""
How the error floor of the 2-Tx problem depends on the two transmitters' geometry.

(a) Cramér-Rao bound (mean MAPE of the two Tx) vs the angle between them, for a
    pair at the same distance and pairs at different distances.
(b) Average floor over the paper's test scenes when only scenes with an angle
    above a threshold are kept, next to the DETR model on the same scenes.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crb_mixture import Bank, precompute, scene_bound
from counterexample import rotate, style, INK, INK2

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
VIOLET, MAGENTA = "#6a4ce2", "#ee7fac"
PAIRS = [(10, 10), (9, 11), (8, 12), (6, 14)]
SEPS = [0, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60]


def sweep(bank):
    rng = np.random.default_rng(5)
    zg = np.random.default_rng(123).standard_normal((4000, 3))
    a = np.array([0.0, 0.0, 1.0])
    rows = []
    for d1, d2 in PAIRS:
        for s in SEPS:
            if d1 == d2 and s == 0:
                continue                                  # identical Tx: unidentifiable
            r = scene_bound(bank, np.array([d1 * a, d2 * rotate(a, s)]), rng, n_mc=80000, z_gauss=zg)
            rows.append(dict(d1=d1, d2=d2, sep=s, mape=np.mean([x["mape"] for x in r]),
                             lab=np.mean([x["mape_labeled"] for x in r])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--detr_csv", required=True, help="per-Tx bound + DETR results on the 2000 test scenes")
    ap.add_argument("--out", default="figures/separation.png")
    args = ap.parse_args()
    df = sweep(Bank(precompute(args.cache)))
    v = pd.read_csv(args.detr_csv)

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0))
    plt.rcParams["font.family"] = "DejaVu Sans"

    ax = axs[0]; style(ax)
    for (d1, d2), c in zip(PAIRS, SLOTS):
        g = df[(df.d1 == d1) & (df.d2 == d2)]
        name = f"{d1} µm ve {d2} µm" + ("  (aynı mesafe)" if d1 == d2 else "")
        if d1 == d2:
            lo = g[g.sep <= 5]; hi = g[g.sep >= 5]
            ax.plot(lo.sep, lo.mape, color=c, lw=2, ls=(0, (3, 2)))
            ax.plot(hi.sep, hi.mape, color=c, lw=2, label=name)
        else:
            ax.plot(g.sep, g.mape, color=c, lw=2, label=name)
    lab = df.lab.mean()
    ax.axhline(lab, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(59, lab - 0.12, f"Her molekülün kaynağı bilinse ≈ %{lab:.1f}", ha="right", va="top", fontsize=9, color=INK2)
    ax.annotate("< 5°: sınır gevşek; iki Tx'i tek\nnoktada birleştirmek daha iyi sonuç verir",
                xy=(4.3, 7.4), xytext=(11.5, 7.2), fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.axvline(10, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(0, 60); ax.set_ylim(0, 8)
    ax.set_xlabel("İki Tx arasındaki açı (derece)", color=INK, fontsize=10)
    ax.set_ylabel("Ulaşılabilecek en düşük MAPE (%)", color=INK, fontsize=10)
    ax.set_title("(a) Biri yakın biri uzaksa, aynı yönde bile ayrılıyorlar\n"
                 "Aynı mesafedeyse açı küçüldükçe zorlaşıyor", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.86))

    ax = axs[1]; style(ax)
    th = np.array([0, 5, 10, 15, 20, 30, 45, 60])
    b = [v.mape[v.sep_deg > t].mean() for t in th]
    dt = [v.detr_mape[v.sep_deg > t].mean() for t in th]
    lb = [v.mape_labeled[v.sep_deg > t].mean() for t in th]
    ax.plot(th, dt, color=MAGENTA, lw=2, marker="o", ms=7, mec="white", mew=1.5, label="DETR (k1nz7ccj)")
    ax.plot(th, b, color=VIOLET, lw=2, marker="o", ms=7, mec="white", mew=1.5, label="Ulaşılabilecek en iyi (sınır)")
    ax.plot(th, lb, color=INK2, lw=1.2, ls=(0, (4, 3)), label="Her molekülün kaynağı bilinse")
    i = list(th).index(10)
    ax.annotate(f"%{dt[i]:.2f}", (10, dt[i]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.annotate(f"%{b[i]:.2f}", (10, b[i]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
    frac = [(v.sep_deg > t).mean() for t in th]
    for t, f in zip(th, frac):
        ax.text(t, 0.12, f"%{100 * f:.0f}", ha="center", fontsize=8, color=INK2)
    ax.text(-1.5, 0.42, "Kalan sahne oranı:", ha="left", fontsize=8, color=INK2)
    ax.set_xlim(-2, 62); ax.set_ylim(0, 5)
    ax.set_xlabel("Varsayılan en küçük Tx açısı (derece): sadece bu açıdan büyük sahneler", color=INK, fontsize=10)
    ax.set_ylabel("Ortalama MAPE (%), makalenin 2000 test sahnesi", color=INK, fontsize=10)
    ax.set_title("(b) \"Açı > 10°\" varsaymak tabanı neredeyse değiştirmiyor\n"
                 "Taban, Tx'leri karıştırmaktan değil molekül rastgeleliğinden geliyor",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.8))

    fig.text(0.01, 0.005, "2 Tx, isabetlerin kaynağı bilinmiyor, N = 10 000, T = 1 s. (a) iki Tx'in MAPE ortalaması, "
             "Cramér–Rao sınırı (açı ≥ 5° için Bayes riskiyle, 8/12, 9/11, 6/14 µm çiftlerinde 0.5–1° açıda MLE ile doğrulandı). "
             "", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=200)
    print(df.pivot(index="sep", columns=["d1", "d2"], values="mape").round(2).to_string())


if __name__ == "__main__":
    main()
