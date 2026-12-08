> **已由最新 142 城结果取代（2026-11-17）**：本 135 城图及统计仅作历史记录。当前主图、逐城表、输入哈希与复现脚本见 [`score_142city_qwen3/ranking_comparison_figures_142city/VP_CITY_RANKING_FIGURE_LOG_142CITY.md`](../../score_142city_qwen3/ranking_comparison_figures_142city/VP_CITY_RANKING_FIGURE_LOG_142CITY.md)。

# VP 城市排名图与模型一致性记录

生成日期：2026-11-17

## 数据范围

135 城 ViT 结果共 **135,000 张**（135 城×1,000），Qwen2.5→ViT 和 Qwen3→ViT 使用相同图片 ID，并核对城市/国家一致。每城 VP 均值对 1,000 张图片等权。这里的「13500」按已有清单核实为 135,000。20 城 VLM 结果为 **10,000 张**（20 城×500），VLM逐图 ID 与图像清单 UUID 一对一匹配。高分表示模型判为更高视觉污染。

## 图件

### Qwen3→ViT：135 城等权均值排名

![Qwen3 ViT ranking](qwen3_vit_city_ranking_135.png)

### Qwen2.5→ViT：135 城等权均值排名

![Qwen2.5 ViT ranking](qwen25_vit_city_ranking_135.png)

### 两个 ViT：135 城逐城市分数一致性

![135-city ViT agreement](vit_135city_score_agreement.png)

正残差表示 Qwen3→ViT 城市均值高于由 Qwen2.5→ViT 均值预测的拟合值，负残差表示低于拟合值。两种颜色分别标记全部城市中正残差最大的5城和负残差最小的5城；每个点用引导线连接到城市名。

- 135 城 ViT：拟合线上方 Perugia、Athens、Glasgow、Kozani、Thessaloniki；拟合线下方 Prague、Stockholm、Florence、Vienna、Lille。
- 20 城 VLM：拟合线上方 Berlin、Brussels、Zagreb、Tallinn、Edinburgh；拟合线下方 Stockholm、Prague、Munich、Rome、Paris。

逐城拟合值和残差分别保存在 `vit_135city_score_agreement_residuals.csv` 与 `vlm_20city_score_agreement_residuals.csv`。

城市均值 Pearson r=0.9517，Spearman ρ=0.9512；城市名次 Spearman ρ=0.9512、Kendall τ=0.8160。名次绝对变化中位数 7 位，平均 9.02 位，最大 37 位。

### 两个 VLM：20 城逐城市标签均值一致性

![20-city VLM agreement](vlm_20city_score_agreement.png)

城市均值 Pearson r=0.8132，Spearman ρ=0.8331；城市名次 Spearman ρ=0.8331、Kendall τ=0.6316。名次绝对变化中位数 3 位，平均 2.70 位，最大 7 位。

## 趋势拟合说明

两张排名图叠加了 VP 均值对排名的线性最小二乘拟合线。由于排名本身按 VP 均值排序，该趋势是描述性展示，不能作为独立模型拟合或验证证据。

## 解释边界

所有相关性均描述模型预测或模型生成标签之间的排序一致性，不是相对人类感知的准确性。135 城 ViT 图像集合含有两套模型各自的 10,000 张训练图片，因此不能称为完全独立测试。20 城 VLM 的 Qwen2.5 与 Qwen3 分数各自在相应成对比较图中归一化；均值相关性用于城市排序对照，不意味着两个分数刻度完全可互换。

## 输入文件 SHA-256

见 `correlation_summary.json` 的 `input_sha256` 字段；脚本运行时逐文件计算。

## 文件

- 图：同名 `.png`（300 dpi）、`.pdf`、`.svg`。
- 数据：`city_means_135.csv`、`city_rank_agreement_135.csv`、`vit_135city_score_agreement_residuals.csv`、`city_means_20_vlm.csv`、`city_rank_agreement_20_vlm.csv`、`vlm_20city_score_agreement_residuals.csv`。
- 指标：`correlation_summary.json`。
- 复现脚本：`vit_vp/make_vp_ranking_comparison_figures.py`。
