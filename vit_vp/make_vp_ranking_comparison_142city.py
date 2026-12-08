#!/usr/bin/env python3
"""Create updated 142-city Qwen2.5/Qwen3 ViT ranking and agreement figures."""
from pathlib import Path
import hashlib
import json
import sqlite3

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, linregress, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/vit_vp_qwen3_10k_v8_20261116/score_142city_qwen3/ranking_comparison_figures_142city"
OUT.mkdir(parents=True, exist_ok=True)
Q3 = ROOT / "output/vit_vp_qwen3_10k_v8_20261116/score_142city_qwen3/image_predictions.csv"
Q3_OLD = ROOT / "output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/image_predictions.csv"
Q25 = ROOT / "output/vit_vp_10k_v8/score_148city_merged/image_predictions_148city.csv"
SOURCE_AUDIT = Path("/media/colin/白/GUVP_archive/mapillary_cn_us_202611/download_audit.sqlite3")

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def corr(x, y):
    return {
        "pearson_r": float(pearsonr(x, y).statistic),
        "spearman_rho": float(spearmanr(x, y).statistic),
        "kendall_tau": float(kendalltau(x, y).statistic),
    }


def ranking_plot(city, model, label, stem):
    rank_col, score_col = f"rank_{model}", f"mean_vp_{model}"
    d = city.sort_values(rank_col).reset_index(drop=True).copy()
    x, y = d[rank_col].to_numpy(float), d[score_col].to_numpy(float)
    fit = linregress(x, y)
    d["linear_fit_vp"] = fit.intercept + fit.slope * x
    d["fit_residual_vp"] = y - d["linear_fit_vp"]
    hi = d.loc[d[rank_col].le(20), "fit_residual_vp"].abs().nlargest(3).index.tolist()
    lo = d.loc[d[rank_col].gt(122), "fit_residual_vp"].abs().nlargest(3).index.tolist()
    d["highlight_group"] = ""
    d.loc[hi, "highlight_group"] = "Highest VP end: 3 largest residuals"
    d.loc[lo, "highlight_group"] = "Lowest VP end: 3 largest residuals"

    fig, ax = plt.subplots(figsize=(8.6, 5.5), layout="constrained")
    ax.scatter(x, y, s=18, alpha=.67, color="#AEBBC8", edgecolors="white", linewidths=.3,
               zorder=2, label="Other cities")
    ax.plot(x, d["linear_fit_vp"], color="#30343B", lw=1.8,
            label=f"Linear fit: y={fit.slope:.4f}x{fit.intercept:+.2f}; R²={fit.rvalue**2:.3f}", zorder=1)
    c_hi, c_lo = "#B23A48", "#28708A"
    ax.scatter(d.loc[hi, rank_col], d.loc[hi, score_col], s=57, color=c_hi, edgecolors="white", linewidths=.7,
               zorder=4, label="Highest VP end: 3 largest deviations")
    ax.scatter(d.loc[lo, rank_col], d.loc[lo, score_col], s=57, color=c_lo, edgecolors="white", linewidths=.7,
               zorder=4, label="Lowest VP end: 3 largest deviations")
    ax.set(xlim=(0, 143), xlabel="City rank by VP (highest → lowest; rank 1 at left)",
           ylabel="Mean image-level VP score (raw model output)",
           title=f"{label}: equally weighted city means (142 cities; 142,000 images)")
    ax.set_xticks([1, 25, 50, 75, 100, 125, 142])
    ax.set_ylim(float(y.min() - .75), float(y.max() + .25))
    ax.legend(loc="upper right", fontsize=7.2)
    ax.text(.012, .025,
            "Each city: arithmetic mean of 1,000 image predictions. Trend is descriptive; rank is defined from these means.",
            transform=ax.transAxes, fontsize=7, color="#444444", va="bottom")
    # Label highlighted points at consistent offsets; endpoints occupy separate x regions.
    for j, idx in enumerate(hi):
        ax.annotate(d.loc[idx, "city"], (x[idx], y[idx]), xytext=(10, 14 - 15*j), textcoords="offset points",
                    fontsize=7.2, color=c_hi, fontweight="bold", zorder=5)
    for j, idx in enumerate(lo):
        ax.annotate(d.loc[idx, "city"], (x[idx], y[idx]), xytext=(-35, 24 - 24*j), textcoords="offset points",
                    fontsize=7.2, color=c_lo, fontweight="bold", ha="right", zorder=5)
    d.to_csv(OUT / f"{stem}_residuals.csv", index=False)
    save(fig, stem)
    return {
        "slope_score_per_rank": float(fit.slope), "intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue**2),
        "highlight_rule": "Three largest absolute OLS vertical residuals among ranks 1–20 and three among ranks 123–142.",
        "highlight_cities": d.loc[hi + lo, ["city", "country", rank_col, score_col, "fit_residual_vp", "highlight_group"]].to_dict("records"),
    }


def agreement_plot(city, stem):
    x = city.mean_vp_qwen25.to_numpy(float)
    y = city.mean_vp_qwen3.to_numpy(float)
    fit = linregress(x, y)
    d = city.copy()
    d["ols_fitted_qwen3"] = fit.intercept + fit.slope*x
    d["ols_vertical_residual"] = y - d["ols_fitted_qwen3"]
    pos = d["ols_vertical_residual"].nlargest(5).index
    neg = d["ols_vertical_residual"].nsmallest(5).index
    stats_score = corr(x, y)
    stats_rank = corr(city.rank_qwen25.to_numpy(float), city.rank_qwen3.to_numpy(float))
    shift = (city.rank_qwen3-city.rank_qwen25).abs()
    fig, ax = plt.subplots(figsize=(8.2, 6.4), layout="constrained")
    ax.scatter(x, y, s=31, alpha=.72, color="#9AAABD", edgecolor="white", linewidth=.4,
               zorder=2, label="Other cities")
    xx = np.linspace(x.min(), x.max(), 200)
    ax.plot(xx, fit.intercept + fit.slope*xx, color="#555555", lw=1.7, zorder=1,
            label="OLS fit")
    ax.scatter(d.loc[pos, "mean_vp_qwen25"], d.loc[pos, "mean_vp_qwen3"], s=67, color="#B23A48",
               edgecolors="white", linewidth=.8, zorder=4, label="Above fit: 5 largest residuals")
    ax.scatter(d.loc[neg, "mean_vp_qwen25"], d.loc[neg, "mean_vp_qwen3"], s=67, color="#28708A",
               edgecolors="white", linewidth=.8, zorder=4, label="Below fit: 5 most negative residuals")
    ax.set(xlabel="Qwen2.5→ViT city mean VP (raw model output)",
           ylabel="Qwen3→ViT city mean VP (raw model output)",
           title="142-city ViT prediction agreement")
    ax.legend(loc="upper left", fontsize=7.2)
    label_items = [(i, "#B23A48") for i in pos] + [(i, "#28708A") for i in neg]
    manual_offsets = {
        "Athens": (-18, 34), "Glasgow": (22, 42), "Thessaloniki": (28, -32),
        "Kozani": (-68, 18), "Perugia": (-65, 34),
        "Florence": (18, -36), "Lille": (-82, -32), "Prague": (20, 22),
        "Stockholm": (20, -38), "Vienna": (40, -18),
    }
    for j, (idx, color) in enumerate(label_items):
        row = d.loc[idx]
        dx, dy = manual_offsets.get(row.city, (12, 14))
        ax.annotate(row.city, (row.mean_vp_qwen25, row.mean_vp_qwen3),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.4, color=color, fontweight="bold", ha="left" if dx > 0 else "right",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": .65, "shrinkA": 10, "shrinkB": 5}, zorder=5)
    summary = (f"n = 142 cities\nPearson r = {stats_score['pearson_r']:.3f}\n"
               f"Spearman ρ = {stats_score['spearman_rho']:.3f}\n"
               f"Kendall τ (rank) = {stats_rank['kendall_tau']:.3f}\n"
               f"Median |rank shift| = {shift.median():.0f}")
    ax.text(.98, .035, summary, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox={"boxstyle": "round,pad=.35", "facecolor": "white", "edgecolor": "none", "alpha": .96})
    d["highlight_group"] = ""
    d.loc[pos, "highlight_group"] = "Above fit: five largest residuals"
    d.loc[neg, "highlight_group"] = "Below fit: five most negative residuals"
    d.to_csv(OUT / f"{stem}_residuals.csv", index=False)
    save(fig, stem)
    return {
        "mean_score_correlations": stats_score, "rank_correlations": stats_rank,
        "rank_shift": {"median_absolute": float(shift.median()), "mean_absolute": float(shift.mean()),
                       "maximum_absolute": int(shift.max()), "exact_same_rank_cities": int((shift == 0).sum())},
        "fit": {"slope": float(fit.slope), "intercept": float(fit.intercept), "r_squared": float(fit.rvalue**2)},
        "highlight_rule": "Five largest positive and five most negative vertical OLS residuals across all 142 cities.",
        "highlight_cities": d.loc[pos.union(neg), ["city", "country", "ols_vertical_residual", "highlight_group"]].to_dict("records"),
    }


def main():
    q3 = pd.read_csv(Q3, dtype={"image_id": str})
    q25_all = pd.read_csv(Q25, dtype={"image_id": str})
    q25_counts = q25_all.groupby(["city", "country"]).size()
    city_keys = q25_counts[q25_counts.eq(1000)].index
    q25 = q25_all.set_index(["city", "country"]).loc[city_keys].reset_index()
    assert len(q25) == len(q3) == 142_000
    assert q25.image_id.is_unique and q3.image_id.is_unique
    assert q25.groupby(["city", "country"]).size().eq(1000).all()
    assert q3.groupby(["city", "country"]).size().eq(1000).all()
    assert set(q25.image_id) == set(q3.image_id)
    q3_by_id = q3.set_index("image_id")
    q25_by_id = q25.set_index("image_id")
    aligned = q25_by_id.join(q3_by_id[["sha256", "city", "country", "predicted_vp_score"]],
                              how="inner", rsuffix="_qwen3", validate="one_to_one")
    assert len(aligned) == 142_000
    assert (aligned.city == aligned.city_qwen3).all() and (aligned.country == aligned.country_qwen3).all()
    assert np.isfinite(aligned.predicted_vp_score).all() and np.isfinite(aligned.predicted_vp_score_qwen3).all()
    if not SOURCE_AUDIT.exists():
        raise FileNotFoundError(f"Required source image audit is not mounted: {SOURCE_AUDIT}")
    old_q3 = pd.read_csv(Q3_OLD, usecols=["image_id", "sha256"], dtype={"image_id": str})
    old_hashes = q3[["image_id", "sha256"]].merge(old_q3, on="image_id", how="inner", validate="one_to_one", suffixes=("_new", "_verified135"))
    assert len(old_hashes) == 135_000 and (old_hashes.sha256_new == old_hashes.sha256_verified135).all()
    extension = q3.loc[~q3.image_id.isin(old_q3.image_id), ["image_id", "sha256"]]
    assert len(extension) == 7_000
    with sqlite3.connect(f"file:{SOURCE_AUDIT}?mode=ro", uri=True) as conn:
        source_hashes = pd.read_sql_query(
            "SELECT uuid AS image_id, sha256 FROM attempts WHERE status='downloaded'", conn
        ).drop_duplicates("image_id")
    audit = extension.merge(source_hashes, on="image_id", how="left", validate="one_to_one", suffixes=("_qwen3", "_source"))
    assert len(audit) == 7_000 and audit.sha256_source.notna().all()
    assert (audit.sha256_qwen3 == audit.sha256_source).all()

    rows = []
    for (city, country), group in aligned.groupby(["city", "country"], sort=True):
        rows.append({"city": city, "country": country, "image_count": len(group),
                     "mean_vp_qwen25": group.predicted_vp_score.mean(),
                     "mean_vp_qwen3": group.predicted_vp_score_qwen3.mean()})
    city = pd.DataFrame(rows)
    assert len(city) == 142 and city.image_count.eq(1000).all()
    city["rank_qwen25"] = city.mean_vp_qwen25.rank(ascending=False, method="min").astype(int)
    city["rank_qwen3"] = city.mean_vp_qwen3.rank(ascending=False, method="min").astype(int)
    city.to_csv(OUT / "city_means_ranks_142.csv", index=False)
    rank_q25 = ranking_plot(city, "qwen25", "Qwen2.5→ViT", "qwen25_vit_city_ranking_142")
    rank_q3 = ranking_plot(city, "qwen3", "Qwen3→ViT", "qwen3_vit_city_ranking_142")
    agreement = agreement_plot(city, "vit_142city_score_agreement")
    city["rank_change_qwen3_minus_qwen25"] = city.rank_qwen3-city.rank_qwen25
    city.to_csv(OUT / "city_rank_agreement_142.csv", index=False)

    meta = {
        "scope": {"cities": 142, "images": 142000, "images_per_city": 1000,
                  "cohort": "Qwen2.5 merged cohort restricted to city-country groups with exactly 1,000 rows; Qwen3 IDs matched one-to-one.",
                  "image_id_matches": 142000, "source_sha256_matches": 142000,
                  "source_hash_method": "135,000 inherited IDs/hashes match the previously source-verified Qwen3 135-city table; 7,000 extension IDs/hashes match source UUID/SHA-256 records in the mounted Mapillary download audit SQLite."},
        "input_sha256": {"qwen3_142city_image_predictions.csv": sha256(Q3),
                         "qwen25_148city_merged_image_predictions.csv": sha256(Q25)},
        "score_handling": "Use the original unmodified model regression outputs; no clipping or rescaling. Values may fall outside 0–10.",
        "city_rank_agreement": agreement,
        "ranking_trend_fits": {"qwen25_vit": rank_q25, "qwen3_vit": rank_q3},
        "interpretation_limits": [
            "Rank trend lines are descriptive because the x-axis rank is defined by the same city means plotted on the y-axis.",
            "The agreement figure compares two model-derived predictors, not human ground truth.",
            "The 142-city cohort includes the 10,000 images used to train each corresponding ViT; it is not an independent test set.",
        ],
    }
    (OUT / "comparison_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    report = f'''# 142 城 ViT VP 排名与模型一致性（当前主版本）

生成日期：2026-11-17

## 数据核对

本版包含 **142 城、142,000 张图片**，每城 1,000 张。Qwen2.5 队列从既有 148 城合并逐图表中按城市—国家组合筛选恰好 1,000 张的城市；Qwen3 逐图表与其按稳定 `image_id` 一对一匹配。共匹配 142,000 个 ID，城市和国家字段一致。Qwen3 哈希核验分两段：原 135,000 个 ID/哈希与此前已完成原图核验的 135 城清单一致；新增 7,000 个 ID/哈希与外置盘下载审计 SQLite 按 UUID 对应的原图 SHA-256 一致。没有依据行号连接。

城市 VP 为每城 1,000 张图的算术均值；排名从高 VP 到低 VP。**未改变或裁剪预测分数**。ViT 原始回归输出可能超出标称 0–10 范围，因此纵轴如实显示原始模型输出。

## 当前排名图

### Qwen3→ViT

![142-city Qwen3 ViT ranking](qwen3_vit_city_ranking_142.png)

### Qwen2.5→ViT

![142-city Qwen2.5 ViT ranking](qwen25_vit_city_ranking_142.png)

排名图中黑线为 VP 均值对排名的 OLS 线性拟合。每个模型分别高 VP 端（排名 1–20）与低 VP 端（排名 123–142）标出拟合垂直残差绝对值最大的 3 城，以颜色和城市名突出。此拟合是描述性趋势，因为排名由图中 VP 均值决定。

### Qwen2.5→ViT 与 Qwen3→ViT 城市均值一致性

![142-city ViT agreement](vit_142city_score_agreement.png)

城市均值 Pearson r={agreement['mean_score_correlations']['pearson_r']:.4f}，Spearman ρ={agreement['mean_score_correlations']['spearman_rho']:.4f}；名次 Spearman ρ={agreement['rank_correlations']['spearman_rho']:.4f}，Kendall τ={agreement['rank_correlations']['kendall_tau']:.4f}。绝对名次变化中位数 {agreement['rank_shift']['median_absolute']:.0f} 位，平均 {agreement['rank_shift']['mean_absolute']:.2f} 位，最大 {agreement['rank_shift']['maximum_absolute']} 位。散点图为 OLS 垂直残差最大的正向 5 城和负向 5 城标注名称并用颜色突出。

## 解释边界

这是两套 ViT 模型派生预测之间的排序与分数一致性，不是人类感知准确率或独立效度验证。142 城比较队列包含各自 10,000 张训练图，不能称为独立测试。Qwen3/Qwen2.5 标签来自不同教师模型，分数不可视为互换真值。

## 文件与复现

- PNG（300 dpi）、PDF、SVG：本目录同名文件。
- 城市均值与排名：`city_means_ranks_142.csv`、`city_rank_agreement_142.csv`。
- 残差和标注明细：各图对应的 `_residuals.csv`。
- 输入 SHA-256、指标及高偏差城市：`comparison_summary.json`。
- 复现脚本：`vit_vp/make_vp_ranking_comparison_142city.py`。

本目录为最新 142 城主结果。此前 135 城图仍保留在 `score_135city_qwen3/ranking_comparison_figures/`，现作为历史版本，不再代表最新完整队列。
'''
    (OUT / "VP_CITY_RANKING_FIGURE_LOG_142CITY.md").write_text(report, encoding="utf-8")
    artifact_hashes = {}
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != "artifact_sha256.txt" and not path.name.endswith("collision-audit.json"):
            artifact_hashes[path.name] = sha256(path)
    (OUT / "artifact_sha256.txt").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in artifact_hashes.items()), encoding="utf-8"
    )
    print(json.dumps({"scope": meta["scope"], "city_agreement": agreement,
                      "qwen25_rank_highlights": rank_q25["highlight_cities"],
                      "qwen3_rank_highlights": rank_q3["highlight_cities"], "output": str(OUT)},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
