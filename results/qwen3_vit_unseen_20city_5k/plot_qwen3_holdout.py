from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, pearsonr, rankdata, spearmanr

folder = Path(__file__).resolve().parent
scores = np.genfromtxt(folder / "city_image_equal_scores.csv", delimiter=",",
                       names=True, dtype=None, encoding="utf-8")
x, y = scores["vlm"], scores["vit"]
assert len(set(scores["city"])) == len(x) == 20
assert np.isfinite(x).all() and np.isfinite(y).all()

slope, intercept = np.polyfit(x, y, 1)
residuals = y - (slope * x + intercept)
order = np.argsort(residuals)
below, above = order[:5], order[-5:]
other = np.setdiff1d(np.arange(len(x)), np.r_[above, below])
rho = spearmanr(x, y).statistic
pearson = pearsonr(x, y).statistic
tau = kendalltau(x, y).statistic
shift = np.median(np.abs(rankdata(x) - rankdata(y)))

ink = "#203445"
fig, ax = plt.subplots(figsize=(12.8, 10.05))
fig.subplots_adjust(left=.085, right=.965, bottom=.095, top=.93)
limits = (2.55, 7.9)
ax.plot(limits, limits, "--", color="#a7b3bf", lw=1.4, label="Equal VP scores")
fit_x = np.array([x.min(), x.max()])
ax.plot(fit_x, slope * fit_x + intercept, color="#43525f", lw=2.6, label="Linear fit")
offsets = {
    "Tampere": (-12, 35), "Uppsala": (-5, 31), "Utena": (-12, -27),
    "Athens": (-24, 24), "Bucharest": (-25, 20), "Ljubljana": (-8, 31),
    "Daugavpils": (-18, -34), "Trondheim": (-42, 7), "Osijek": (24, -26),
    "Luxembourg": (33, -20), "Reading": (41, -6), "Dublin": (22, -20),
    "Bratislava": (19, -29), "Lisbon": (28, -11),
}
for ids, color, size, label in [
    (other, "#a8b6c5", 59, "Other cities"),
    (above, "#ac304a", 87, "Above fit · 5 largest positive residuals"),
    (below, "#17687e", 87, "Below fit · 5 most negative residuals"),
]:
    ax.scatter(x[ids], y[ids], c=color, s=size, edgecolors="white",
               linewidths=.7, label=label, zorder=3)
    if label == "Other cities":
        continue
    for i in ids:
        city = scores["city"][i]
        ax.annotate(city, (x[i], y[i]), xytext=offsets.get(city, (15, 18)),
                    textcoords="offset points", ha="center", va="center",
                    color=color, weight="bold", fontsize=13, zorder=4,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.9,
                                    shrinkA=5, shrinkB=7))

ax.set(xlim=limits, ylim=(1.75, 7.1))
ax.set_xlabel("Qwen3-VL mean city VP (0–10)", fontsize=15, color=ink, labelpad=9)
ax.set_ylabel("Qwen3-trained ViT mean city VP (0–10)", fontsize=15, color=ink, labelpad=10)
ax.set_title("Qwen3-VL vs Qwen3-trained ViT", fontsize=26, color=ink, pad=17)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=13, length=5)
ax.legend(frameon=False, loc="upper left", fontsize=14, labelcolor=ink)
summary = (f"20 unseen cities · 5,000 matched images\n"
           f"250 images per city, equal image weights\n"
           f"Spearman ρ = {rho:.3f}\nPearson r = {pearson:.3f}\n"
           f"Kendall τ = {tau:.3f}\nMedian absolute rank shift = {shift:g}")
ax.text(.97, .055, summary, transform=ax.transAxes, ha="right", va="bottom",
        color=ink, fontsize=15, linespacing=1.24)
fig.savefig(folder / "Qwen3_VLM_vs_ViT_20city_5k.png", dpi=200, facecolor="white")
print(summary)
print("Above:", scores["city"][above], "Below:", scores["city"][below])
print(f"Mean city score difference (ViT − VLM): {np.mean(y-x):.3f}")
