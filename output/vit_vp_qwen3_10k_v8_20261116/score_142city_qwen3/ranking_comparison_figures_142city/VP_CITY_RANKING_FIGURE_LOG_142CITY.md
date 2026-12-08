# 142 城 ViT VP 排名与模型一致性（当前主版本）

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

城市均值 Pearson r=0.9543，Spearman ρ=0.9533；名次 Spearman ρ=0.9533，Kendall τ=0.8186。绝对名次变化中位数 7 位，平均 9.32 位，最大 37 位。散点图为 OLS 垂直残差最大的正向 5 城和负向 5 城标注名称并用颜色突出。

## 解释边界

这是两套 ViT 模型派生预测之间的排序与分数一致性，不是人类感知准确率或独立效度验证。142 城比较队列包含各自 10,000 张训练图，不能称为独立测试。Qwen3/Qwen2.5 标签来自不同教师模型，分数不可视为互换真值。

## 文件与复现

- PNG（300 dpi）、PDF、SVG：本目录同名文件。
- 城市均值与排名：`city_means_ranks_142.csv`、`city_rank_agreement_142.csv`。
- 残差和标注明细：各图对应的 `_residuals.csv`。
- 输入 SHA-256、指标及高偏差城市：`comparison_summary.json`。
- 复现脚本：`vit_vp/make_vp_ranking_comparison_142city.py`。

本目录为最新 142 城主结果。此前 135 城图仍保留在 `score_135city_qwen3/ranking_comparison_figures/`，现作为历史版本，不再代表最新完整队列。
