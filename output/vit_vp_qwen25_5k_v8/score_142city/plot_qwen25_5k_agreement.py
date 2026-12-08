"""Plot descriptive agreement of city means for the same street images."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
KEYS = ["image_id", "mapillary_image_id", "city", "country", "sha256"]
SCORE = "predicted_vp_score"
LABEL_OFFSETS = {
    "gemma": {"Rome": (-30, 28), "Tallinn": (-27, 54), "Prague": (-13, 25),
              "Albacete": (-43, -46), "Perugia": (7, -53), "Malmoe": (28, -33),
              "Vigo": (28, -19), "Kozani": (2, -16)},
    "qwen3": {"Florence": (-44, 7), "Vienna": (-29, 26), "Rome": (-11, 30),
              "Kozani": (-32, -17), "Albacete": (-5, -48), "Perugia": (39, -16)},
}

def read_predictions(path):
    return pd.read_csv(path, usecols=KEYS + [SCORE],
                       dtype={"image_id": str, "mapillary_image_id": str})

comparison = sys.argv[2]
inputs = {
    "qwen3": ("Qwen3 5k ViT", "output/vit_vp_qwen3_5k_v8/score_142city/image_predictions.csv"),
    "gemma": ("Gemma E4B 5k ViT", "output/vit_vp_gemma_e4b_5k_v8/score_142city/image_predictions.csv"),
}
reference_label, reference_path = inputs[comparison]
qwen25_label = "Qwen2.5 5k ViT"
old = read_predictions(ROOT / reference_path)
new = read_predictions(OUT / "image_predictions.csv")
assert len(old) == len(new) == 142000
paired = old.merge(new, on=KEYS, how="outer", validate="one_to_one",
                   indicator=True, suffixes=("_reference", "_qwen25"))
assert len(paired) == 142000 and paired.image_id.is_unique and paired._merge.eq("both").all()
scores = [SCORE + "_reference", SCORE + "_qwen25"]
assert np.isfinite(paired[scores].to_numpy()).all()
groups = paired.groupby(["city", "country"])
city = groups[scores].mean()
assert len(city) == 142 and groups.size().eq(1000).all()
x, y = (city[c].to_numpy() for c in scores)
r = pearsonr(x, y).statistic
rho = spearmanr(x, y).statistic
tau = kendalltau(x, y).statistic
rank_shift = np.median(np.abs(rankdata(-x) - rankdata(-y)))
slope, intercept = np.polyfit(x, y, 1)
residual = y - (slope * x + intercept)
order = np.argsort(residual)
above, below = order[-5:], order[:5]
other = np.setdiff1d(np.arange(len(city)), np.r_[above, below])
print(f"n={len(city)} r={r:.6f} rho={rho:.6f} tau={tau:.6f} rank_shift={rank_shift:g}")
for i in np.r_[above, below]:
    print(city.index[i][0], round(x[i], 3), round(y[i], 3), round(residual[i], 3))

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8.4,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.linewidth": 0.6, "text.color": "#203649",
                     "axes.labelcolor": "#203649"})
fig, ax = plt.subplots(figsize=(7.68, 6.03))
fig.subplots_adjust(left=0.085, right=0.963, bottom=0.095, top=0.938)
low = np.floor(min(x.min(), y.min()) * 2) / 2 - 0.1
high = np.ceil(max(x.max(), y.max()) * 2) / 2 + 0.1
ax.set(xlim=(low, high), ylim=(low, high),
       xlabel=f"{reference_label} mean city VP",
       ylabel=f"{qwen25_label} mean city VP")
ax.xaxis.set_major_locator(MultipleLocator(1))
ax.yaxis.set_major_locator(MultipleLocator(1))
ax.plot([low, high], [low, high], linestyle="--", color="#a4afbb",
        linewidth=0.85, label="Equal VP scores")
fit_x = np.array([x.min(), x.max()])
ax.plot(fit_x, slope * fit_x + intercept, color="#43515f", linewidth=1.65, label="Linear fit")
ax.scatter(x[other], y[other], s=23, color="#a7b6c5", edgecolor="white",
           linewidth=0.48, zorder=3, label="Other cities")
for indices, color, label in ((above, "#af3048", "Above fit · 5 largest positive residuals"),
                              (below, "#146981", "Below fit · 5 most negative residuals")):
    ax.scatter(x[indices], y[indices], s=40, color=color, edgecolor="white",
               linewidth=0.6, zorder=4, label=label)
    for index in indices:
        name = city.index[index][0]
        offsets = LABEL_OFFSETS[comparison]
        dx, dy = offsets.get(name, (0, 14 if index in above else -14))
        ax.annotate(name, (x[index], y[index]), xytext=(dx, dy),
                    textcoords="offset points", color=color, weight="bold",
                    ha="center", va="center", zorder=5,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.55,
                                "shrinkA": 1, "shrinkB": 4})
ax.legend(loc="upper left", frameon=False, fontsize=9.2)
ax.set_title(f"{qwen25_label} vs {reference_label}", pad=10.5, fontsize=15)
ax.text(0.97, 0.05,
        f"142 cities · 142,000 matched images\n"
        f"1,000 images per city, equal image weights\n"
        f"Spearman ρ = {rho:.3f}\nPearson r = {r:.3f}\nKendall τ = {tau:.3f}\n"
        f"Median absolute rank shift = {rank_shift:g}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.4, linespacing=1.15)
pdf = Path(sys.argv[1])
fig.savefig(pdf.with_suffix(".pdf"))
fig.savefig(pdf.with_suffix(".svg"))
fig.savefig(OUT / f"qwen25_5k_vs_{comparison}_city_agreement.png", dpi=300)
