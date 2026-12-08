# GUVP ViT→VP 会话交接

## 2026-12-03：分割与 Elastic Net 的 142 城预测完成

- CUDA 超时后从 118,592 张续跑，约 15:49 完成。SQLite 和逐图 CSV 均为 142,000 张，原图 ID、哈希和顺序与 Qwen3 5k ViT 队列一致，分数均有限。逐城均值复算通过，142 城各 1,000 张，20 城城市校正、122 城全局校正，标记 5,000 张训练图。结果位于 `output/segmentation_qwen3_5k_v8/score_142city/`。

## 2026-12-03：分割与 Elastic Net 的 142 城预测启动

- 复现 Qwen3 5k 原始面积占比最终 Elastic Net 拟合，标准化及原始比例系数均与历史表一致。保留原预测器的城市校正规则，20 个训练城市用训练集城市均值，122 个未见城市用训练集全局均值。继续使用原 DeepLabV3+ 772k 整图流程。
- 16 图 pilot 通过，训练图面积占比与既有导出一致。全量按冻结 142 城清单逐图核验 SHA-256，SQLite 批次保存，可续跑。服务 `guvp-seg-qwen3-5k-142city.service`，脚本 `segmentation/score_qwen3_5k_142city.py`，结果 `output/segmentation_qwen3_5k_v8/score_142city/`。

## 2026-12-03：早期分割与 Elastic Net 迁移至 Qwen3 V8 5k

- 将已核验的 20 城各 250 张图按 UUID 对齐 Qwen3 V8 TrueSkill 目标。复用早期 Mapillary Vistas v2 DeepLabV3+ R50-D8 772k 权重，经当前白盘挂载路径加载，固定单尺度等比整图 CUDA 推理。低、中、高 3 张试跑通过，导出 124 类面积占比并通过闭合校验。
- 全量入口和结果位于 `output/segmentation_qwen3_5k_v8/`，后台服务 `guvp-seg-qwen3-5k.service`。分割后运行早期城市内校正的 raw-share 与 CLR Elastic Net、10×5 外层嵌套 CV 及 250 次 bootstrap。仅使用 0–10 VP 为目标。该评估对应已见城市中的分折，标签来自共享比较图，系数描述城市内关联。

- 全量完成。验证 20 城各 250 图、124 类像素比例闭合、raw 和 CLR 各 50 外折、250 次 bootstrap。raw MAE 1.610、R² 0.300、Spearman 0.571，CLR MAE 1.574、R² 0.328、Spearman 0.567，城市均值基线 MAE 1.955。48 个类别通过预设稳定性阈值。结果见 `output/segmentation_qwen3_5k_v8/regression/REPORT.md`。

## 2026-12-03：Qwen2.5 5k 的 142 城预测与一致性图完成

- 142,000 图全部完成，142 城各 1,000 张，5,000 张训练图已标记，三种子集成分数复算通过。推理用时 5,334.3 秒。
- 同一批图按 ID、城市及原图 SHA-256 配对，每城图片等权取均值。与 Gemma 5k、Qwen3 5k 的两张 2304 × 1809 PNG 位于 `output/vit_vp_qwen25_5k_v8/score_142city/`。Pearson r 分别为 0.929 和 0.944，Spearman ρ 为 0.922 和 0.946。

## Qwen2.5 5k ViT 对 142 城全量预测已启动

- 按用户授权，对前两套模型使用的冻结队列执行 142 城各 1,000 图的 CUDA 预测。新 Qwen2.5 5k 三种子模型由 `vit_vp/score_142city_qwen3_5k.py --teacher qwen25` 显式选择，验证模型哈希与原图 SHA-256。服务 `guvp-qwen25-5k-142city.service`，输出目录 `output/vit_vp_qwen25_5k_v8/score_142city/`，SQLite 按批写入并支持续跑，完成后导出逐图与逐城 CSV。

## Qwen2.5 V8 5,000 图独立 ViT 拟合与 142 城对比图

- 用户授权用 Qwen2.5 5k 成对比较训练第三套 ViT。输入为已校验 GitHub 归档的 Qwen2.5-VL-7B-Instruct V8 TrueSkill 分数。重核 5,000 张原图的 SHA-256 和解码，逐图目标与分数表完全匹配。三套实验使用同一图像顺序、冻结缓存索引和部署配置，每 seed 从原始 DINOv3 新初始化。独立目录 `output/vit_vp_qwen25_5k_v8/`，后台服务 `guvp-qwen25-5k-train.service`，日志 `training.log`。
- Qwen2.5 5k 部署训练已完成三 seed 各 8 轮，三份权重哈希匹配、参数有限、两个微调层均更新。GPU 重载真实街景成功，分数 6.969398。部署位于 `output/vit_vp_qwen25_5k_v8/deployment/finetuned_last2_v8/`。
- 使用先前的同图每城 1,000 图等权平均及线性拟合，生成 Gemma 5k vs Qwen3 5k、Gemma 5k vs Qwen2.5 10k 的 142 城对比 PNG，2304 × 1809 像素。两个文件位于 `output/vit_vp_gemma_e4b_5k_v8/score_142city/`，脚本 `plot_gemma_agreement.py`。两组 Pearson r 分别为 0.949 和 0.929，Spearman ρ 为 0.960 和 0.925。

## 2026-12-02：Gemma E4B 5k ViT 的 142 城预测完成

- CUDA 推理用时 5,638.8 秒，峰值 CUDA allocated 1.191 GiB。验证 142,000 个唯一图像，142 城各 1,000 图，与 Qwen3 5k 的图像 ID、顺序及原图哈希完全一致。三种子预测有限，平均值复算通过，标记 5,000 张训练图。逐图与逐城结果位于 `output/vit_vp_gemma_e4b_5k_v8/score_142city/`。

## 2026-12-02：Qwen3 142 城全量结果验证完成，Gemma 142 城预测启动

- Qwen3 5k 全量于约 21:44 完成，核验 142,000 个唯一图像、142 城各 1,000 图、三种子和平均预测均有限，5,000 张图标记为训练集重叠。逐图和逐城表见 `output/vit_vp_qwen3_5k_v8/score_142city/`。
- 按用户授权，使用同一冻结队列启动 Gemma E4B 5k DINOv3 三种子 GPU 预测。沿用 `vit_vp/score_142city_qwen3_5k.py --teacher gemma-e4b`、逐图 SHA-256 核验和 SQLite 续跑，systemd 用户服务 `guvp-gemma-e4b-5k-142city.service`，结果及日志单独写入 `output/vit_vp_gemma_e4b_5k_v8/score_142city/`。

## 2026-12-02：Qwen3 5k ViT 对 142 城全量预测已启动

- 用户授权对既有固定队列 142 城×1,000 图重新预测。使用新 Qwen3 5k 的三种子部署权重，核对原始 DINOv3 和三份权重哈希。以旧 142 城逐图表的 ID、地理元数据及原图哈希作清单，与 148 城合并表中每城恰好 1,000 图的子集逐条匹配，预测时核验原图 SHA-256。5,000 张训练图标记为训练集重叠。
- 运行入口 `vit_vp/score_142city_qwen3_5k.py`，systemd 用户服务 `guvp-qwen3-5k-142city.service`，输出 `output/vit_vp_qwen3_5k_v8/score_142city/`。同目录 `run.log` 查看进度，SQLite 按批写入，可用原命令续跑。全部覆盖后生成 `image_predictions.csv` 与 `city_summary.csv`。

## 2026-12-02：Gemma E4B V8 5,000 图独立 ViT 部署拟合与双模型发布

- 用户授权按 Qwen3 5k 流程训练 Gemma 并上传双模型部署权重。使用 `vit_vp/prepare_qwen3_5k.py --teacher gemma-e4b` 核验标签及 20 城每城 250 张图的 SHA-256 和解码。两次实验图像、顺序及冻结缓存索引一致，Gemma 使用独立的 V8 TrueSkill 逐图分数。沿用旧 10k 部署配置，从原始 DINOv3 和新预测头起步，CUDA 训练三个 seed 各 8 轮。
- Gemma 部署目录 `output/vit_vp_gemma_e4b_5k_v8/deployment/finetuned_last2_v8/`。三份权重哈希匹配、参数有限，每个 seed 的两个微调层均已更新。真实街景 GPU 重载验证通过，同一图 Gemma 7.003419、Qwen3 6.266165。未启动 142 城批量预测，未重新运行嵌套交叉验证。
- GitHub 分支 `vit-vp-5k-deployments` 已推送，提交 `bf41bcdaad6abb0932e8f15992463d6d75fe2817`。分支包含两套部署元数据、六份微调权重和部署说明 `docs/VIT_VP_5K_DEPLOYMENTS.md`。从远端独立重新下载六份微调权重和已有原始 DINOv3 权重，共七个 LFS 对象，大小与 SHA-256 全部匹配。

## 2026-12-02：Qwen3 V8 5,000 图独立 ViT 部署拟合

- 用户授权下载最新 5k 实验归档，并按旧 Qwen2.5 10k 部署流程用 Qwen3 5k 标签拟合。GitHub 归档快照 `7fffb86b34efa8dd3516e3847160b815c932b5bb` 下 `experiments/qwen-5k/` 的 37 个文件已在 `output/vit_vp_qwen3_5k_v8/sources/` 保存并逐文件验证 Git blob 哈希。三组逐图结果覆盖同样 5,000 个 UUID，成对审计共享 32,500 个唯一对。Qwen3 成绩归档提交 `f93f5362f4cf806a6f717db2d86b1e4f53964e13`。
- Qwen3 5k UUID 是已核验的 Qwen2.5 10k 图片子集。清单和缓存准备入口为 `vit_vp/prepare_qwen3_5k.py`，当前“白”盘挂载于 `/media/colin/白1`。通过旧 10k 原图清单核验原始 SHA-256、解码，匹配原始 DINOv3 冻结前缀缓存。训练复用 `vit_vp/train_final_10k.py` 和旧 10k 选型，采用独立输出目录和原始预训练 checkpoint，以三个新初始化预测头拟合。计划见实验方案第 11.6 节，日志位于输出根目录。
- 已完成 20 城各 250 图的 SHA-256 和解码核验。在 RTX 5060 上完成三个 seed 各 8 轮训练，三份权重哈希匹配、参数有限、每个 seed 的两个微调层均发生更新。部署目录 `output/vit_vp_qwen3_5k_v8/deployment/finetuned_last2_v8/`，由 `vit_vp/predict_finetuned.py --model-dir` 显式加载并使用原始 DINOv3 权重。真实街景 GPU 重载推理通过，分数 6.266165，见 `smoke_prediction.csv`。旧 Qwen2.5 和 Qwen3 10k 两套部署的六份权重哈希均保持匹配。该实验为全量部署拟合，未重跑城市嵌套交叉验证。

## 2026-11-16：Qwen3 20 城 10k 标签 ViT 独立实验

- 用户明确授权本地训练，来源 `origin/qwen3-10k-comparison` 完整提交 `cc06b315ba75e661c760814ca45ac1f6c428c83a`；分数与小文件精确提取到 `output/vit_vp_qwen3_10k_v8_20261116/sources/`，不切分支、不拉取大型审计 LFS，不上传任何结果。
- 本地训练/推理核心代码与 `hpc-10k-deploy` (`1843ed8387b9548dede06213862e0c2ea32d8405`) 和 `local-10k-v8-deployment` (`4c774fdcbcd832331be85e2273ca61d10d084bac`) 完全相同。新入口 `vit_vp/{prepare_qwen3_10k.py,run_qwen3_10k_local.py,train_qwen3_10k.py,verify_qwen3_10k.py}`；不修改旧训练入口。
- 原图10,000张 SHA-256 与HPC清单全部一致、完整解码通过，20城各500张，新旧清单UUID/城市完全匹配且哈希唯一；标签0–10、高分更污染。初次环境导出遇到既有pip内部ImportError，改用importlib.metadata记录依赖，不修改环境。白盘单份edge512缓存10,000份已完成（约12.07GiB），项目prefix符号链接及provenance哈希已保存。16图CUDA前后向pilot通过，保存前/两次重载真实图预测均为4.332792471413022。正式三seed各8轮已全部完成，权重及model.json/fit_config.json已写入 `deployment/finetuned_last2_qwen3_v8/`；24轮日志保存在 `training.log` 和部署目录epoch_metrics.jsonl，每轮约43秒，无batch调整。三seed均通过保存前后真实图预测复现。11,000图最终推理与Qwen2.5比较已完成，报告 `output/vit_vp_qwen3_10k_v8_20261116/REPORT.md`、三seed权重哈希及GPU smoke验证通过。用户随后要求开始VP评分，已新建可SQLite续跑脚本 `vit_vp/score_135city_qwen3.py`，使用Qwen3新三seed模型完成白盘现有135城×1000图推理：135,000/135,000覆盖，逐图SHA-256与既有完整性清单核验，输出每seed及算术平均均有限；每城恰好1,000张。耗时5,050秒，峰值CUDA allocated 1.191GiB。逐图 `output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/image_predictions.csv`，逐城均值/中位数 `city_summary.csv`，审计 `prediction_audit.json`。其中10,000训练图属in-sample；预测来自Qwen3派生标签模型，不是人类真值。旧Qwen2.5输出未覆盖。
- 固定沿用 Qwen2.5 选出的可比基线：原始 DINOv3、blocks 10/11 + MLP、edge512、backbone LR1e-5、8 epochs、seed42/137/2026、microbatch4/accumulation16。添加损失和耗时日志，不改变训练算术。Qwen3 标签与 Qwen2.5 严格隔离。
- 旧精确外折城市可从 OOF 恢复并已保存；未找到10k精确内折文件，旧360次内层搜索累计49.09小时，暂不重跑嵌套CV。不能引用旧Qwen2.5 OOF为Qwen3验证。部署拟合不等于泛化，跨城全图成对标签也不隔离教师信息。完成后需验证三权重/重载/真实图GPU推理，并对指定10k重叠图及1k非训练城市图比较两个ViT预测。


## 2026-11-11：142 城定量汇总与实验笔记

- 已从 148 城合并逐图表筛出 142 城×1,000 图，生成 `output/paper_quantitative_analysis_20261111/{REPORT.md,city_scores.csv,cohort_audit.json,analyze.py}`。142,000 图 ID 和 Mapillary ID 无重复，坐标完整，与 10k 训练清单重叠 10,000 图/20 城；原城市均值复算误差小于 9e-16。城市图片等权均值中位数 4.283；同图网格等权与图片等权排名 Spearman 0.9556，56 城变化至少 10 位。解释和网格公式见报告；外置盘当时未挂载，未复核原图和半径距离。未训练或进行模型推理。

## Qwen3 本地模型清理（2026-11-09）

- 用户明确要求删除本地和“白”盘的 Qwen3 模型权重，保留旧实验结果，不能动 Qwen2.5。已删除“白”盘 Qwen3-VL-8B 原始 Hugging Face 缓存（约 17.55 GB）及系统盘对应符号链接，另删除 `GUVP_storage/qwen3_vl_8b_nf4_export/` 的 6 个 NF4 权重分片（约 6.38 GB）；导出说明、配置、索引和测试记录保留，索引指向的分片现已不存在。
- GitHub `qwen3-vl-8b-nf4-backup` 分支仍指向 `c3b1e104d9d67af80127efd9afc25f7ddd7c8484`，未删除远端；之前 LFS 可下载性和大小已核对，但未独立完整下载核哈希。Qwen3 旧实验结果文件及 Qwen2.5 3B/7B 模型路径存在，未删除或修改。白盘可用空间由约 3.6 GiB 增至约 26 GiB。

## 缓存清理（2026-11-09）

- 按用户要求清除当前不使用、可重建的缓存：旧 V8 1,200 图 `output/vit_vp_v8_1200_citycv/prefix_after_block10/edge*/*.npz` 2,400 文件（2,356,867,072 字节），旧 1,000 图 `output/vit_vp_1000_v1/features/prefix_after_block10/edge*/*.npz` 2,000 文件（1,970,053,120 字节）。保留 CSV 索引和 metadata.json，但其中引用的 NPZ 当前不存在；复现实验时须重新生成。部署权重和结果未删除。
- 清理 pip、uv 下载缓存及 Conda 压缩包和索引缓存；未删除 Conda 环境、Hugging Face 模型/数据缓存、研究数据及“白”盘回收站。确认 guvp-vlm 的 torch/transformers/bitsandbytes 可导入、CUDA 可见，10k 部署三个权重文件存在；未运行完整模型。系统盘可用空间约从 11 GiB 增至 18 GiB；白盘约 3.6 GiB 可用，回收站约 6 GiB，未动。

## Qwen3-VL-8B NF4 备份（2026-11-08）

- 按用户要求，从“白”盘本地 `Qwen/Qwen3-VL-8B-Instruct` 原始缓存 revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`，按项目已有 bitsandbytes NF4 double quantization 配置在 CUDA 导出量化模型，保存在 `/media/colin/白/GUVP_storage/qwen3_vl_8b_nf4_export/`，约 6.0 GiB、6 个 safetensors 分片；原始缓存保留。
- 已上传 GitHub 独立分支 `qwen3-vl-8b-nf4-backup`，提交 `c3b1e104d9d67af80127efd9afc25f7ddd7c8484`，6 个 Git LFS 对象上传完成，远端 LFS 批量下载接口确认 6 个对象可下载且大小匹配；未独立下载全部对象重新哈希。主分支及本地工作区未切换。
- 本地导出后 CUDA 重载成功；512 像素单图、最多 32 token 测试通过，原始尺寸首测显存不足。用户表示当前显卡无法运行其 Qwen3 推理工作负载，因此不得据此认为原有成对评分任务可运行。上传说明和 `reload_smoke_test.txt` 中保留测试范围。不是微调模型。

## Nature Cities 研究定位备忘录

- 用户要求保存投稿潜力与研究路线分析。详见 `docs/NATURE_CITIES_RESEARCH_MEMO_20261108.txt`：推荐研究问题、证据边界、文献先例、人工验证和空间公平路线，以及后续 Codex 的阅读与行动规则。该文档是有日期的研究判断，不表示用户已确定最终路线，也不授权启动新实验、采集或招募；最新实验状态仍以本文件为准。
- 用户进一步提出以 AI 派生评分为视觉污染审美提供参考和研究范式；备忘录第八节记录候选定位、稳定性与人类效度要求、V6/V9 分歧预实验构想及已有先例。仍属研究建议，不代表新实验已执行。

## 2026-11-07：10k V8 部署完成

- 东京评分后按用户要求新建图片链接文件夹 `city_image_views/Tokyo_Japan/`，1,000 个链接均指向“白”盘已评分图片，并在 `city_image_views/city_folder_index.csv` 中登记；当前查看文件夹索引共 149 城，但既有 148 城及 142 城评分表未改动。
- 东京 1,000 图的 10k V8 三 seed 集成评分已完成：逐张源文件 SHA-256 核验，原模型及三 seed 哈希与 148 城结果一致。平均 VP 4.4560，中位数 4.4026；加入此前每城至少 1,000 图的 142 城作为描述性比较时为 143 城第 61（分高排前）。逐图输出及汇总 `output/vit_vp_10k_v8/score_tokyo_1000/`，脚本 `vit_vp/score_tokyo_10k.py`；原有 148/142 城表未被修改。东京样本为东京站 6 km 范围内街景，日本未在欧洲模型训练城市中，跨地区排名是探索性模型预测而非人工真值。
- 2026-11-08：用户要求尝试东京 1,000 图采样。以东京站附近 (35.6812,139.7671) 为中心，6 km Mapillary 瓦片预检得到 17,704 个符合元数据规则的独立序列、119 个占用网格、49/49 瓦片成功；结果 `output/mapillary_tokyo_survey_6km/`。已启动目标 1,000 图的空间轮转下载，进程 PID 993028，日志 `output/mapillary_tokyo_download.log`，独立数据目录 `/media/colin/白/GUVP_archive/mapillary_tokyo_202611/`；对照欧洲 135,000 + 先前中美 8,046 张哈希，逐图解码及内容去重。已完成 1,000/1,000 图下载及解码，哈希和采集序列均唯一，尚未进行 VP 评分；与 148 城评分数据库分开，避免修改已冻结数据集。
- 用户要求为 148 个已评分城市各建图片查看文件夹：`city_image_views/` 已创建/核对 148 个城市目录、143,046 个指向“白”盘原图的符号链接，既有 Paide 1,000 链接保留；图片数量见 `city_image_views/city_folder_index.csv`，脚本 `vit_vp/create_city_image_views.py`。六个中国产图少于 1,000，目录按实际数量包含；查看需要挂载白盘，编辑链接目标会改动原图。
- 用户要求排除样本不足 1,000 张的城市：已去掉武汉、广州、成都、南京、深圳、杭州，剩余 142 城且每城均 1,000 图；按原始平均 VP 降序重新计算 1–142 名。纯英文完整图、4 张分段图和排序数据位于 `output/vit_vp_10k_v8/score_148city_merged/english_visualizations_1000_only/`，由 `vit_vp/plot_148_city_rankings.py --full-sample-only` 生成；原 148 城结果保留。
- 用户要求 148 城 VP 排名纯英文可视化：已由 `vit_vp/plot_148_city_rankings.py` 从最终 148 城排名表生成 1 张完整长图及 4 张分段 PNG，均在 `output/vit_vp_10k_v8/score_148city_merged/english_visualizations/`；城市、国家、名次、均值和样本量均显示，少于 1,000 张标星，图注注明模型派生与跨地区比较限制。已校验 148 个连续名次、PNG 可解码并目视检查版式。
- 2026-11-08：按用户要求使用与 135 城完全相同的 10k V8 三种子模型给新增中美 8,046 张图评分，并与原有 135,000 张合并。任务开始前对比 model.json、基础权重与三个 seed 哈希，推理时对每张新图片重算 SHA-256；GPU 8046/8046 完成（约 251 秒，峰值 CUDA allocated 1.136 GiB）。合并表 143,046 唯一图片、148 城，10,000 张训练图显式标记；输出 `output/vit_vp_10k_v8/score_148city_merged/{image_predictions_148city.csv,new_cn_us_image_predictions.csv,city_rankings_148.csv,run_metadata.json}`，代码 `vit_vp/score_cn_us_and_merge.py`。城市按图片等权均值降序，表中标记不足 1,000 图城市。新地理区域未验证人类效度，6 个中国城市图片不足 1,000，跨城市排序及比较须谨慎解释。
- 中美城市图片下载已完成（2026-11-08 进度核实）：上海、纽约、洛杉矶、芝加哥、旧金山、波士顿、西雅图各 1,000 张；广州 185、深圳 413、成都 118、武汉 145、杭州 86、南京 99，共 8,046 张。SQLite 审计和文件存在性核对：8,046 文件均存在，SHA-256 和序列 ID 各 8,046 个唯一。图片与审计位于 `/media/colin/白/GUVP_archive/mapillary_cn_us_202611/`；后六城因 12 km 候选不足未达 1,000。未下载北京、未做模型推理。

- 用户随后明确要求直接删除可重建的 10k 训练前缀缓存：2026-11-07 已停止 Git LFS 备份和自动清理流程，删除 10,000 个 NPZ（系统盘 5,000、白盘 5,000），保留 index.csv 和 metadata.json。GitHub `backup-10k-prefix-cache-20261107` 只有第一片已验证，属于不完整备份，不可当作全量恢复来源；第二片上传未完成提交。三份模型权重删除后重新校验哈希通过，135 城结果仍在，中美下载继续。清理后系统盘剩约 12 GiB、白盘约 9.9 GiB。
- 按用户请求核查磁盘和上传：135 城逐图预测、模型排名对比、已完成中美候选调查及相关脚本推送至 `backup-135city-survey-20261107`，核心 CSV 的 GitHub blob 哈希与本地一致；该分支基于已验证 LFS 的 10k 部署分支。清理已推送的 `/tmp/guvp-10k-publish` 临时工作区及 LFS 验证副本，系统盘释放约 2.1 GiB。细节和未清理的数据目录见 `docs/STORAGE_AUDIT_20261107.md`；10k 前缀缓存后来按用户明确要求已直接删除；进行中的中美下载没有移动或清理。
- 用户要求对上次已调查城市除北京外均尝试下载每城 1,000 张。已启动 `vit_vp/download_cn_us_sample.py`（PID 639470，日志 `output/mapillary_cn_us_download.log`），依次处理上海、纽约、洛杉矶、芝加哥、旧金山、波士顿、西雅图；上海前 72 张已下载并解码/hash 审计。广州、深圳、成都、武汉、杭州、南京的 12 km 元数据查询 PID 638371，日志 `output/mapillary_cn_other_survey_12km.log`；第二批等待脚本 `vit_vp/wait_download_cn_us_remaining.sh` 会等待前一批和查询结束，再处理这 6 城（日志 `output/mapillary_cn_us_download_remaining.log`）。数据、逐图 SQLite 审计及最终汇总位于 `/media/colin/白/GUVP_archive/mapillary_cn_us_202611/`；按 6/8/10/12 km 优先、网格轮转、一序列一图、SHA-256 排重（含欧洲图像）和 1 GiB 剩余空间阈值运行。该任务现已完成，最终数量见本节最新记录；部分城市因 12 km 候选不足未达 1,000。未对北京下载，未启动 VP 推理。
- 用户要求调查中美城市是否有符合现有 1,000 图/城规则的 Mapillary 图片。2026-11-07 实时瓦片元数据预检完成 8 个中国和 6 个美国城市（6 km 半径、非全景、一序列一图、质量分可用时≥0.25）；美国 6 城候选均超过 1,000，中国 8 城未达到。另对北京、上海检查 12 km：分别 702、1,104 个候选序列。上海（12 km）、纽约（6 km）各随机抽 10 图下载/解码，均成功且各自哈希唯一。均仅为候选预检，尚未 1,000 图全量下载/解码/去重；华盛顿查询缓慢中止、费城未完成，不做判断。报告与明细 `output/mapillary_cn_us_survey_202611/`，扩圈结果 `output/mapillary_cn_survey_12km/`，脚本 `vit_vp/survey_mapillary_cn_us.py`。未开始采样建集或模型推理。
- 135 城新旧模型排名对比已完成：旧 1,200 训练图 V8 模型与新 10,000 训练图 V8 模型的 135,000 张预测按图片 ID 一对一匹配，城市一致，每城均 1,000 张；每城按图片等权平均，污染分数越高排名越前。城市排名 Spearman ρ=0.9722，绝对排名位移中位数 5，最大 28。排序表 `output/vit_vp_10k_v8/compare_135city_models/city_rankings_135.csv`，完整及摘要图同目录，脚本 `vit_vp/compare_135city_models.py`。两模型的 VLM 标签尺度、训练样本不同，10k 模型的 10,000 训练图片包含在比较集中；此为相同图上的描述性模型对比，不表示真实污染变化或独立验证。
- 135 城×1,000 张的 10k V8 三种子集成预测已完成：135,000/135,000 图片按清单顺序完全匹配，135 城均为 1,000 张，所有 seed 及平均分有限；训练图与预测集重叠 10,000 张。预测分数范围 −0.6084 至 11.5711，214 张超出 0–10，保留原模型输出未截断。逐图结果 `output/vit_vp_10k_v8/score_135city/image_predictions.csv`，逐城算术均值/中位数 `city_summary.csv`，恢复数据库及运行元数据同目录，日志 `output/vit_vp_10k_v8/score_135city.log`；GPU 推理耗时约 5,489 秒，峰值 CUDA allocated 1.191 GiB。模型使用 VLM 派生标签，不等于人工真值；逐城汇总为图片等权均值而非既有空间网格等权指标。
- 用户要求用新 10k 三种子集成对“白”盘 135 城×1,000 张全部图片预测 VP，任务已完成（`vit_vp/score_135city_10k.py`，原 PID 114254，日志 `output/vit_vp_10k_v8/score_135city.log`）。明确指定并校验 `output/vit_vp_10k_v8/deployment/finetuned_last2_v8`，未使用旧模型；64 图 pilot 已完成，其中一图与单图标准推理相差 5.8e-8。按批次持久保存到 `output/vit_vp_10k_v8/score_135city/predictions.sqlite3`，完成后输出 `image_predictions.csv` 和 `city_summary.csv`；中断可用相同命令续跑，元数据校验阻止模型/清单混用。早期实测约 27 图/秒，粗略预计约 1.5 小时，以实际进度为准。全量覆盖已核验；10,000 张训练图属于预测集内样本，不得把该预测当独立验证。
- GitHub `local-10k-v8-deployment` 分支已包含 10k 结果、部署配置、脚本和三份 Git LFS 权重；已从远端独立重新下载三对象并逐一核对 SHA-256。原工作区 `main` 和其未提交修改未被切换或覆盖。

- 已从 `hpc-10k-vp-results` 提交 `5843efc94274a05c342b54c515543b7fbe518b6e` 获取 10,000 图 V8 VLM 分数、清单及城市交叉验证结果；“白”盘 10,000 张实际图片的 SHA-256 与 HPC 清单全部匹配。输入清单和标签来源在 `output/vit_vp_10k_v8/{image_manifest.csv,label_provenance.json}`。
- 原始 DINOv3 权重初始化，训练最后两层和回归头：edge 512、backbone LR 1e-5、8 epochs、seeds 42/137/2026。三个模型及 `model.json`、`fit_config.json` 位于 `output/vit_vp_10k_v8/deployment/finetuned_last2_v8/`；均与元数据 SHA-256 相符。V8 分数是 VLM/TrueSkill 派生标签，并非人工真值。
- RTX 5060 CUDA 上的单图和三图目录推理通过，同一图结果一致；峰值 CUDA allocated 0.994 GiB。三次未见城市 CV MAE 分别为 0.9523、0.9581、0.9498。训练日志与 smoke 结果在 `output/vit_vp_10k_v8/`；全数据训练拟合不作为泛化评估。
- 推理使用 `vit_vp/predict_finetuned.py`，必须显式指定 `--model-dir output/vit_vp_10k_v8/deployment/finetuned_last2_v8`，否则使用旧模型。训练前缀缓存曾占约 12.96 GB、跨系统盘和“白”盘；日常推理不需要，现已按用户要求删除。

最后更新：2026-10-25。

## 现在要记住什么

用户希望用 **DINOv3 ViT-B/16 直接预测视觉污染分数**，替代部署时先语义分割、再 Elastic Net 回归的流程。该方向主要追求预测性能，可以接受缺少语义元素解释。用户已要求设计实验，并将其保存为未来 Codex 可读取的持久上下文。

详细方案唯一入口：[VIT_VP_EXPERIMENT_PLAN.md](VIT_VP_EXPERIMENT_PLAN.md)。本文件只记录摘要与进度。启动说明见 [AGENTS.md](AGENTS.md)。

用户于 2026-10-20 提出扩展研究构想：在人类校准标签基础上，检验可复现的新 taxonomy、DINOv3 跨城市/国家预测、街区热点及独立社会指标关联。总体方法计划为 [PLAN_20261020.md](PLAN_20261020.md)，它是未来研究提案，不是已执行实验的记录；不自动授权新的全球数据采集、付费服务、招募评分者或训练任务。该扩展与现有 1,000 图 ViT 研究的边界已补充到 `VIT_VP_EXPERIMENT_PLAN.md`。

2026-10-20：按用户要求保存 V9 概念提示词草案：[prompts/vp_pairwise_definition_v9_draft.txt](prompts/vp_pairwise_definition_v9_draft.txt)。它参考 Scientific Reports 2026 论文中的七类可见污染线索，同时保留整体感知比较任务，并明确分数锚点、普通城市元素不自动算污染、只依据可见证据。**这是未测试草案**；不覆盖 V8，不改变已有 V6/V8 标签来源，也未用于已完成或运行中的推理。

2026-10-20：按用户进一步明确的范围启动 1,200 图 V9 标签实验，仅进行 Qwen VLM + V9 提示词 + 成对比较 + TrueSkill，不运行 ViT。详细协议见 `VIT_VP_EXPERIMENT_PLAN.md` 的 11.2 节；V9 是独立候选标签版本，未取代原 V6/V8 标签。

## 已核实的数据和既有成果（2026-10-19）

- 项目路径：`/home/colin/GUVP_pairwise_ranking`。
- 元数据：`data/expansion_750/images_manifest_1000.csv`。
- 图片：`data/expansion_750/street_images_1000/<uuid>.jpg`。
- 标签：`output/vlm_expansion_1000/perception_scores.csv`；目标列 `visual_pollution_score_0_10`，越大越污染。
- 1,000 图、20 个欧洲城市、每城 50 图；UUID 与分数一对一匹配，图片已逐一解码并完成内容哈希与近重复审核。
- 来源为 Mapillary 912 图、KartaView 88 图；80 张标记为全景图。
- 本地标签审计确认教师为 Qwen2.5-VL 7B，提示词 **v6**。不要将 README 中 HPC 的 V8 工作流当成本地现有标签的版本证据。
- 比较审计：`output/vlm_expansion_1000/pair_audit.csv`；有效投票：`data/expansion_750/vlm_pairwise_votes.csv`。
- 6,500 对中有 5,146 个有效非平局、270 个平局、1,084 个无效对；每图有效比较 6–13 次。
- 投票 winner 表示更干净；TrueSkill mu 越大越干净，当前 VP 分数是对 mu 做反向 min-max 缩放。标量目标不能弄反方向。
- 旧语义特征：`output/segmentation_expansion_1000/elastic_net_ready.csv`，来自 Mapillary Vistas v2 的 DeepLabV3+ R50 136k 微调权重。
- Mapillary Vistas v2 原始训练/验证数据已归档至外置盘 `/media/colin/白/GUVP_archive/mapillary_vistas`；原路径 `/home/colin/datasets/mapillary_vistas` 是指向该位置的符号链接。仓库旧分割配置仍能沿用原路径，但外置盘未挂载时分割训练会无法读取原始集。当前 ViT→VP 实验仅使用已导出的 124 类语义 CSV 作基线，不读取 Mapillary 原始图像。
- 历史 Elastic Net 外层折均值：MAE 1.5503、RMSE 1.9078、R² 0.3095、Spearman 0.5610；来源 `output/vp_pollution_elastic_net_expansion_1000/`。这是已见城市设置的历史参考，需要共同划分重跑后比较。
- 文件 SHA-256 已写入完整计划；后续实施应重新核对。

## 已设计的核心实验

1. 预训练 DINOv3 ViT-B/16，先冻结编码器：Ridge 是首个模型，小型 MLP 是非线性对照；后续只微调最后 2 个 block。不能跳过冻结基线直接宣称完整微调更优。
2. 主评价是未见城市：5 折外层城市互斥，每折约 800 训练/200 测试；训练城市内再做 4 折调参，预设 3 套外层划分。另设已见城市中的空间分组评估。
3. 所有模型使用共同划分；预测头标准化、特征选择、超参数、早停和尺度标定均只能使用训练/内层验证数据。
4. 默认保留完整图像，长边 512、边长适配 patch=16；384 为对照。比较 CLS、patch mean 和拼接，排除 register/storage tokens。具体预算见完整计划。
5. 主目标是预测固定 VLM 标签；这些 TrueSkill 标签由全局比较图共同生成，需披露标签依赖，并增加仅训练子图监督、留出比较边评估的严格验证。
6. 主指标 MAE，辅助 RMSE/R²/Spearman/Pearson、城市与来源等分组误差；用按城市的配对 bootstrap 比较同一批 OOF 预测。模型家族选择也放在内层。
7. 当前 0–10 是样本内相对尺度；部署固定标签版本和缩放，不能对每批新图重新缩放。对人类感知的结论需要独立人工验证。
8. 语义特征＋Elastic Net 是重跑对照。Transformer 架构优势如要单独主张，需要额外控制预训练等因素的架构比较。

## 当前实施状态

| 阶段 | 状态 | 已有证据 / 未完成工作 |
| --- | --- | --- |
| 实验设计与持久化 | 已完成 | 完整计划、项目入口、本交接文件；`/home/colin/AGENTS.md` 提供从用户主目录启动的阅读入口 |
| P0 数据冻结与审核 | 已完成 | 1,000 张解码成功；唯一哈希无重复；人工审核 4 个 dHash 候选，确认 3 对近重复、1 对误报；产物在 `output/vit_vp_1000_v1/` |
| P1 固定划分 | 主方案已完成 | 三个种子各 5 折未见城市外层和 4 折内层；空间分组评估仍待建立 |
| P2 冻结表征基线 | 已完成 | DINOv3 ViT-B/16 严格加载；384/512 特征缓存；嵌套 Ridge 与语义 Elastic Net 共同城市折比较已完成 |
| P3 非线性与有限微调 | 已完成 | 冻结 MLP、最后两层微调、3,000 条 OOF 配对核验及 2,000 次按城市配对 bootstrap 均完成；报告已更新 |
| P4 稳健性与严格隔离 | 核心评估已完成 | 250m 同城空间分组、100m 缓冲敏感性、训练比较边隔离均已完成；来源/全景细分、标签顺序敏感性和学习曲线仍待补充。另启动 4 个未见欧洲城市的外部一致性评估，Qwen V6 评分在运行中 |
| P5 选型与部署 | 已完成微调模型全数据拟合及单图推理 | `deployment/finetuned_last2/` 含 3 个种子权重和配置；`vit_vp/predict_finetuned.py` 支持单图/目录并校验哈希；GPU 单图 smoke inference 通过 |

### 当前结果、资源与下一步

- 冻结 Ridge 的未见城市 OOF：MAE 1.2447、RMSE 1.5679、R² 0.5340、Spearman 0.7310（3 次重复的均值）。同折语义 Elastic Net：MAE 1.6155、RMSE 1.9915、R² 0.2482、Spearman 0.5351。结果见 `output/vit_vp_1000_v1/REPORT.md`；标签来自 VLM 比较图，不是人工真值。
- 冻结 Ridge 目前选定的全数据部署输入为 384 长边 patch mean，alpha=1000；部署产物是初步可运行版本，不应把全数据拟合结果当泛化性能。
- 冻结特征 MLP 三重复平均：MAE 1.2522、RMSE 1.5801、R² 0.5267、Spearman 0.7240。它在每个外层折的内层选择中都选择 patch mean；对 Ridge 的逐图平均 OOF 配对城市 bootstrap（5,000 次）差值 MLP−Ridge：MAE +0.0003（95% CI −0.0211 至 +0.0226），RMSE +0.0061（−0.0182 至 +0.0302），Spearman −0.0057（−0.0180 至 +0.0051）。没有可辨别的优势；部署暂留 Ridge。MLP 代码与结果在 `vit_vp/fit_frozen_mlp.py` 和 `output/vit_vp_1000_v1/frozen_mlp/`。
- 同城新地点空间嵌套评估（250m city-centered grid，3 repeats）：Ridge MAE 1.217 ± 0.009、RMSE 1.541 ± 0.007、R² 0.550 ± 0.004、Spearman 0.741 ± 0.005；语义 Elastic Net MAE 1.601 ± 0.017。100m 训练隔离缓冲敏感性结果几乎相同（Ridge MAE 1.217 ± 0.010；每折训练保留 753–779 图）。这一评估仍预测全局冻结的 Qwen/TrueSkill 标签。
- 严格比较边隔离实验：每个训练折只用两端都在训练子集的有效比较重算 TrueSkill 训练标签；内层用验证子集内部比较边选型；测试只评价两端都在外层留出城市内的有效比较。每次重复约 1,025 条测试边；DINOv3 Ridge pairwise accuracy 0.759 ± 0.013，语义 Elastic Net 0.685 ± 0.012。外层训练比较图覆盖全部 800 张并连通；测试边图 4–10 个分量，12–28 张测试图片在每折没有测试比较边，因此结论仅针对观测到的留出边。产物在 `output/vit_vp_1000_v1/edge_isolated_unseen_city/`。
- Mapillary 原始训练/验证集（40,001 个文件，约 19 GB）已完整复制至 NTFS 数据盘 `/media/colin/白/GUVP_archive/mapillary_vistas`；逐文件 checksum 比对无差异后移除系统盘副本，并创建原路径兼容软链接。系统盘从约 3.5 GB 可用升至约 22 GB；外置盘还剩约 30 GB。外置盘需保持挂载以继续使用原始集。
- 最后两层微调使用同一未见城市嵌套划分：3 次重复 × 5 个外层城市折，内层 4 折选择 384/512 分辨率及 3 个 backbone 学习率，最长 60 epoch、patience 20；冻结前 10 个 block 的 prefix 特征已缓存。逐折结果在 `output/vit_vp_1000_v1/finetune_last2/`，配置记录于 `resume_config.json`。2026-10-19 15:59 左右完成训练；360/360 个内层候选、15/15 个外层折和 3,000 条 OOF 预测齐全，`run_metadata.json` 记录 CUDA 运行及峰值分配显存 2,844,343,808 bytes（约 2.65 GiB）。三重复微调均值：MAE 1.1857（SD 0.0100）、RMSE 1.4990（SD 0.0075）、R² 0.5741（SD 0.0043）、Spearman 0.7531（SD 0.0031）、Pearson 0.7578（SD 0.0028）。
- 2026-10-19 16:53 完成配对城市聚类 bootstrap：`vit_vp/compare_finetune_ridge.py` 验证了 3,000 条完全匹配的 repeat/image OOF 行、15 个完整测试折、每折 4 个城市/200 图、每城每重复 50 图；bootstrap 2,000 次、20 个城市为 cluster、seed 20261019。微调相对同折冻结 Ridge 的三重复平均 OOF：MAE 1.1768 vs 1.2312，差 −0.0543，95% CI [−0.0794, −0.0271]；RMSE 差 −0.0622 [−0.0903, −0.0330]；Spearman 差 +0.0169 [+0.0052, +0.0274]；相对 MAE 降低 4.41% [2.22%, 6.40%]。相对同折语义 pooled Elastic Net 的 MAE 差 −0.4282 [−0.5359, −0.3383]，降低 26.68% [21.81%, 31.90%]，超过计划中的 5% 实用参考。城市 bootstrap 对 20 个 cluster 的不确定性是近似估计；重复划分不是独立样本。标签仍为全局 Qwen/TrueSkill VP，不是人工评分。报告 `output/vit_vp_1000_v1/REPORT.md` 已更新；配对 OOF、指标、bootstrap 表和元数据均在 `finetune_last2/`。
- 2026-10-19 17:00 前完成全数据部署拟合：从 15 个 outer-fold 内层选择记录汇总得到 edge 512（11/15 众数）、backbone LR `1e-5`（15/15）、head LR `1e-4`、weight decay `0.01`，epoch 使用 `refit_epochs` 中位数 16；在全部 1,000 图上以 seeds 42/137/2026 各训练一个模型。模型产物 `output/vit_vp_1000_v1/deployment/finetuned_last2/{model.json,seed_*.safetensors}`，三份权重各约 57.1 MB，元数据记录 SHA-256、标签均值/标准差和训练环境。新增 `vit_vp/train_final_finetune.py` 与 `vit_vp/predict_finetuned.py`，后者对三 seed 分数取算术平均，并校验基础 ViT 与微调权重哈希。`py_compile` 通过；CUDA 单图推理通过，示例训练图输出 5.6607（仅证明模型装载/推理成功，不是泛化性能）。全数据模型训练拟合结果不可作为泛化估计，正式性能仍引用嵌套 OOF。

上表的“未开始”指本方案的实施记录。若后续会话发现其他地方已有相关产物，应核对其配置、标签和来源后更新，不能仅凭此表断言磁盘上不存在任何 ViT 权重。

## 当前外部城市一致性评估（2026-10-20，已完成）

- 用户要求从 4 个新增城市抽样 200 张图，分别用 Qwen + V6 流程和已部署 ViT 预测，再对独立归一化分数做相关性分析。该实验是外部标签一致性/排序关联分析，不训练或调整 ViT。
- 外部图像来自 KartaView（四城各 50 张），因为当前未配置 Mapillary token 且候选池筛选后 KartaView 提供了满足数量的合格序列。城市为 Chisinau、Stuttgart、Bern、Hildesheim。该来源与原训练样本（以 Mapillary 为主）不同，城市与来源效应无法在本实验完全拆开，因此结果要作为来源变化下的外部一致性证据谨慎解读。
- 抽样依据：good/day/no glare/reflection、每个序列至多一图、空间网格轮转后以固定随机种子 20261019 抽样。图片下载后均可解码且 SHA-256 唯一；相对于训练集 1,000 张图的 dHash 审核没有近重复候选。清单、抽样元数据、候选和下载日志在 `data/external_vp_4city_200/`。
- 对 200 张图构造固定连通图：每图恰有 13 次参与、总 1,300 个无序对，其中同城 600、跨城 700；种子 20261020。配对清单为 `data/external_vp_4city_200/pairs_200_13_per_image.csv`。
- ViT 推理已完成：调用三种子 DINOv3 ViT-B/16 last-two-block 微调集成，不再训练，预测文件 `output/external_vp_4city_200/vit_predictions.csv`。
- Qwen V6 评分已完成：参数为 Qwen2.5-VL-7B-Instruct、FairEval MEC+BPC V6、MEC=3、batch=1、复用 prefix cache、max_pixels=401408、temperature=1、max_new_tokens=192、seed=42、NF4 double quantization + BF16、关闭 CPU offload；设备 RTX 5060。1,300/1,300 对、7,800 个 MEC 方向样本（2,600 个生成批次）完成；得到 1,014 条校准票，286 对为无效/平局/排除；TrueSkill 评分覆盖 200 张图。运行耗时约 18,826 秒，峰值 CUDA allocated 5.88 GiB。产物在 `output/vlm_external_4city_200_v6/`。
- 外部关联分析已完成：运行 `vit_vp/analyze_external_correlation.py`，Qwen 和 ViT 分数按 image_id 一对一覆盖 200/200 图，并分别在该 cohort 上 min-max 到 [0,10]。总体 Pearson r=0.7646、Spearman ρ=0.7346；按城市分别的 Spearman：Bern 0.6948、Chisinau 0.7103、Hildesheim 0.7614、Stuttgart 0.7287；先去除城市内均值再合并的 Pearson r=0.7654、Spearman ρ=0.7168。逐图合并结果为 `output/external_vp_4city_200/external_qwen_vit_scores.csv`，指标为 `external_correlations.csv`，分析说明为 `external_analysis_metadata.json`。独立 min-max 不改变 Pearson/Spearman；MAE/RMSE 依赖当前归一化尺度，城市中心化行则表示中心化分数差异，均不是外部绝对校准误差。
- 本实验比较的是 ViT 与 Qwen V6 生成标签的一致性，不等于与人类感知或人工标注一致。样本只有 4 城、图片来自 KartaView，而训练数据主要来自 Mapillary，城市效应与来源效应不能完全拆开；相关数值作描述性证据，不据此宣称全球泛化或使用逐图独立假设的显著性。

## 当前 V9 1,200 图 VLM 成对评分（2026-10-20，已完成）

- 用户明确的范围：Qwen VLM + V9 提示词 + pairwise comparison + TrueSkill 生成 VP score；不运行 ViT 推理、微调或相关性分析。
- 输入为 1,000 张主数据（20 城）+ 4 个外部城市各 50 张，共 1,200 张唯一图片；来源组成 Mapillary 912、KartaView 288。输入清单分别为 `data/expansion_750/images_manifest_1000.csv` 与 `data/external_vp_4city_200/images_manifest.csv`。
- `vit_vp/prepare_v9_1200.py` 已创建 `data/vlm_v9_1200/`，图片用符号链接暂存，不复制约 325 MB 外部图像；已对所有 1,200 张执行图片解码校验。固定随机重标号的连通 13-regular 比较图：7,800 对，每图恰好 13 对，种子 20261020；其中 339 对同城、7,461 对跨城。配对图已覆盖 24 城，每城 50 张。
- 正式 MEC+BPC preflight 已通过：7,800 对、46,800 个方向样本。当前运行实际使用优化版提示词 `prompts/vp_pairwise_definition_v9_optimized_draft_20261020.txt`，版本 `vp-definition-score-v9-optimized-draft-20261020`，strip 后 SHA-256 `b9ef4a76b1d4b46c056793bb706dac0d783e23dc4be14db3504a4c7e131b26cd`。注意 V9 输出分数越低代表越干净，故运行参数使用 `lower_is_cleaner`。
- 推理配置沿用 200 图成功设置：本地 RTX 5060、Qwen2.5-VL-7B-Instruct、本地 HF 权重缓存、batch=1、prefix cache、max_pixels=401408、MEC=3、temperature=1、max_new_tokens=192、seed=42、NF4 double quantization + BF16（支持时）。计算时间规划按 200 图实测外推约 31 小时；这是粗略估计，需用新任务进度重估。
- 暂存和固定配对文件：`data/vlm_v9_1200/images_manifest_1200.csv`、`pairs_1200_13_per_image.csv`、`pair_design.json`。正式运行脚本：`scripts/run_vlm_v9_1200_and_score.sh`；实际结果目录：`output/vlm_v9_1200_gpuonly_optimized/`。
- V9 任务于 2026-10-20 16:14 完成：审计覆盖 7,800/7,800 对（46,800 个方向样本），其中 6,639 张有效校准票，1,161 对为平局/无效；推理耗时约 44,136 秒（12.26 小时），峰值 CUDA allocated 5.94 GiB。TrueSkill 产物覆盖 1,200/1,200 张图，`visual_pollution_score_0_10` 按污染方向 min-max 至 [0,10]。Q-score 与 TrueSkill 汇总相关为 Pearson r=0.9654、Spearman ρ=0.9646；这反映同一投票数据的两种聚合方式，不是独立验证。审计、票数、进度、耗时、排序摘要及分数分布图均在上述结果目录。
- V6/V9 逐图对照已完成：V6 主图 1,000 张与外部 200 张均和 V9 1,200 张 ID 全匹配。因为 V6 两批来自独立比较图，分别报告 cohort 内排序：主图 Spearman ρ=0.687，外部图 ρ=0.580；按各自 cohort 将 V9 重缩放至 0–10 后 MAE 分别为 1.338、1.412。两个 cohort 的 top 10% 高污染图片重合分别为 51/100、10/20；24 城城市 Spearman 中位数 0.632（范围 0.354 Tallinn–0.795 Krakow）。逐图合并表和完整限制见 `output/vlms_v6_v9_score_comparison_1200/REPORT.md`。
- V9 仍是未做人工校准的提示词草案，生成分数只是这批图和该比较图内的模型派生相对标签；不得称为人类 ground truth，也不覆盖 V6/V8。

## 当前 V9 ViT 图像级留出评估（2026-10-20，已完成）

- 用户要求沿用 DINOv3 ViT-B/16 last-two-block + patch-mean MLP 方案，清除之前的微调权重，以 V9 标签前 1,000 张训练、最后 200 张作图像级留出评估。实际从固定原始 DINOv3 预训练 checkpoint 重置训练；没有加载 V6 微调权重。超参数固定为 edge 512、backbone/head LR 1e-5/1e-4、weight decay .01、16 epochs、seeds 42/137/2026；前 1,000 张上做 3 repeats × 5 城市外层折，随后以全部 1,000 张拟合三种子集成。
- 200 张留出图没有进入训练脚本、内部划分、选型或早停。数据冻结和图结构审计由 `vit_vp/prepare_v9_holdout_1000_200.py` 生成，训练由 `vit_vp/train_v9_1000_holdout.py` 完成，单独留出预测由 `vit_vp/evaluate_v9_200_holdout.py` 完成；监控脚本为 `vit_vp/monitor_v9_training.sh`。
- 内部 3-repeat OOF 指标：MAE 1.1151/1.1137/1.1166，Spearman ρ 0.6665/0.6615/0.6655，Pearson r 0.6948/0.6908/0.6926（各 repeat 均在 1,000 张开发图上做城市留出）。
- 200 张图像级留出：MAE 1.0531、RMSE 1.3261、R² 0.3343、Spearman ρ 0.5482、Pearson r 0.5919、平均预测偏差 +0.1043；四城 macro Spearman ρ 0.5329。城市明细、逐图预测和完整解释在 `output/vit_vp_v9_holdout_1000_200/REPORT.md`、`holdout_metrics_by_city.csv`、`holdout_predictions.csv`。
- V9 标签来自同一张 1,200 图连通比较图，训练/留出分区间存在 1,790 条有效比较边；留出图内部有效比较图有 60 个连通分量。故本实验严格隔离了最后 200 张图与 ViT 拟合和模型选择，结论称为“图像级留出评估”；标签来源仍共享比较图信息，不能称为独立标签验证或人工感知验证。该限制已写入 `partition_audit.json` 和报告。

## 当前 V9 ViT 城市隔离 900/300 评估（2026-10-20，已完成）

- 用户要求重设计为 900 训练 / 300 测试，并重新从原始权重微调。为防止同城泄漏，测试集按完整城市留出：保留原先四个外部城市 Bern、Chisinau、Hildesheim、Stuttgart（200 张），再按固定 seed 20261020 从原 20 城抽出 Madrid、Prague（100 张）；其余 18 个原始城市共 900 张训练。训练和测试城市/图像均无交集。
- 使用与之前相同的 DINOv3 ViT-B/16 last-two-block + patch-mean MLP 架构，从 SHA-256 `9a21ac3d...dc8b` 的原始预训练 checkpoint 初始化；不加载任何 V6/V9 微调权重。配置固定 edge 512、LR 1e-5/1e-4、weight decay .01、16 epochs，三种子 42/137/2026；不做测试集选型或早停。准备、训练、评估脚本分别为 `vit_vp/prepare_v9_holdout_900_300.py`、`vit_vp/train_v9_900_300.py`、`vit_vp/evaluate_v9_900_300.py`。
- 300 张总体测试：MAE 1.0684、RMSE 1.3533、R² 0.4032、Spearman ρ=0.6142、Pearson r=0.6464。城市宏平均 Spearman ρ=0.5621。
- 测试子组：四个外部城市 200 张，Spearman ρ=0.5513、Pearson r=0.5929、MAE 1.0562；两个原始队列留出城市 100 张，Spearman ρ=0.6937、Pearson r=0.7129、MAE 1.0926。逐城结果见 `output/vit_vp_v9_holdout_900_300/test_metrics_by_city.csv`。
- V9 目标仍是既有 1,200 图联合比较图的 TrueSkill + 全局 min-max 分数；900/300 间有 2,395 条有效比较边。300 张测试图内部有效比较图有 27 个分量、12 张图没有测试集内部有效边。因此图像和城市对 ViT 完全留出，标签仍受联合比较图构造影响。完整协议和限制见 `output/vit_vp_v9_holdout_900_300/REPORT.md` 与 `partition_audit.json`。
- 用户质疑训练速度后，按其“从头微调”要求在全新目录 `output/vit_vp_v9_holdout_900_300_fresh/` 再跑了一次同协议训练和测试。新 run 从同一 SHA-256 原始 DINOv3 checkpoint 新建模型，没有恢复上次微调文件；仍按既定协议只解冻最后两个 block 和 MLP 头，前缀特征来自原始 checkpoint 缓存。新结果与首次运行相符：300 张总体 Spearman ρ=0.6141、Pearson r=0.6464、MAE=1.0683；外部 200 张 Spearman ρ=0.5511、Pearson r=0.5929。该重复运行确认流程，但不是全 12 个 block 解冻的端到端微调。
- 用户要求 900/300 改用与 1,000/200 相同的 3-repeat×5-fold OOF + final fit 方法。该运行已在 `output/vit_vp_v9_holdout_900_300_cv/` 完成：仅用训练清单中的 900 图/18 城生成内部 city folds，每折 700 或 750 train、200 或 150 validation；每折 3 seeds、16 epochs；15/15 折共 2,700 条 OOF 预测齐全，最终三种子模型也已拟合。内部重复 OOF 均值：MAE 1.1304、RMSE 1.4313、R² 0.4633、Spearman ρ 0.6527、Pearson r 0.6814。最终 300 张六城测试：MAE 1.0683、RMSE 1.3531、R² 0.4033、Spearman ρ 0.6143、Pearson r 0.6465；测试评估于 2026-10-20 完成。训练脚本不读取测试清单；但该测试集此前已用于同配置的 900/300 评估，不能称全新盲测。详细结果在该目录 `REPORT.md`、`test_metrics.json`、`test_metrics_by_city.csv`、`test_predictions.csv`。监测脚本 `vit_vp/monitor_v9_900_300_cv.sh`。
- 后续 LoRA 候选方案已写入 `VIT_VP_EXPERIMENT_PLAN.md` 11.3：在最终两层的 Q/V 投影加 LoRA（r=8、alpha=16、dropout=.05），冻结基础权重并训练回归头；复用相同 3×5 city OOF 与 last-two-block 全量微调对照。方案尚未执行；当前环境未安装 PEFT。现有 300-test 基线结果已公开，未来该集上的 LoRA 数值应作为复用测试集对照，若需要全新确认则需新增封存测试数据。

## 下一步

V9 1,200 图 VLM、1,000/200 图像级留出、900/300 简化拟合及 fresh rerun 均已完成。900/300 的 3×5 OOF 补充运行及最终测试评估也已完成，结果见 `output/vit_vp_v9_holdout_900_300_cv/REPORT.md`。LoRA 候选方案已记录在实验计划 11.3，尚未运行；既有 V6 四城一致性结果保持不变。本周汇总见 `WEEKLY_VIT_PROGRESS_2026-10-20.md`。

代码目录：`vit_vp/`；实验结果目录：`output/vit_vp_1000_v1/`。

## 持续更新格式

每次推进后直接修改上方阶段表，并补充一条简短记录：

`日期｜完成了什么｜配置/数据版本｜产物路径｜实际校验结果｜运行状态或阻塞｜下一步`

维护摘要和完整计划之间的一致性；不要将此文档变成逐条工具调用日志。

### 记录

- 2026-10-19：完成 DINOv3 权重部署、`guvp-vit` 隔离环境、P0 审核、P1 城市划分、冻结 Ridge/Elastic Net/MLP、250m 同城空间评估、100m 缓冲敏感性和严格比较边隔离 OOF。冻结 Ridge 在全部三种验证视角均优于语义基线；MLP未提高 Ridge 表现。Mapillary 原始数据已校验后归档到外置 NTFS 盘，系统盘剩余约22 GB。下一步有限微调最后两个 Transformer block。
- 2026-10-19：启动最后两个 DINOv3 block 的完整嵌套微调；prefix 缓存约 1.97 GB，RTX 5060 显存使用约 3.5 GB。逐内层折原子写入候选分数，配置锁定并可续跑。最先完成的候选内层折分数记录在上方；尚无外层 OOF 或微调对 Ridge 的正式比较，运行中。
- 2026-10-19：完成 last-two-block 微调的 3×5 外层 OOF、配对城市聚类 bootstrap（2,000 次）和报告更新。相对冻结 Ridge 的平均 OOF MAE 降低 4.41%（95% city-bootstrap CI 2.22%–6.40%）；相对语义 Elastic Net 降低 26.68%（21.81%–31.90%）。有限微调评估阶段完成；下一步全数据拟合并制作微调模型推理包。
- 2026-10-19：完成三种子全数据微调部署模型与单图推理脚本；训练 epoch=16 是 15 个 nested-CV refit epochs 的中位数；CUDA smoke inference 成功。最终部署文件见 `output/vit_vp_1000_v1/deployment/finetuned_last2/`，研究报告已同步。下一阶段为来源/全景、标签顺序敏感性和学习曲线。
- 2026-10-20：核验本地无 ViT/Qwen 任务仍在运行、RTX 5060 当前空闲；四城外部 V6 运行已完成，1,300 对结束，输出 200 张 Qwen/TrueSkill 分数；与既有 200 张 ViT 预测合并并完成相关分析。总体 Spearman ρ=0.7346，城市内中心化后 ρ=0.7168。将分析表的误差列名改为适用于普通 min-max 和中心化尺度的通用名称后重写产物。结果仅说明该四城 KartaView 子集上 ViT 与 Qwen 标签的一致程度；完整限制及产物见“当前外部城市一致性评估”。
- 2026-10-20：准备并通过正式 preflight 的 V9 1,200 图 MEC+BPC 任务。固定 7,800 对、每图 13 对、图连通、MEC=3、AB/BA、V9 prompt hash 已记录；启动 Qwen2.5-VL-7B-Instruct 推理及 TrueSkill 后处理。单独产物目录为 `output/vlm_v9_1200/`；当前运行状态需看其 progress.log/run.log，而不把预估工期当成完成承诺。
- 2026-10-20：V9 优化提示词运行已确认停在 337/7,800 对；审计与当前提示词哈希、模型及推理参数全部匹配。03:58 从断点续跑，已通过 preflight，跳过 337 个完整配对并开始后续推理；TrueSkill 后处理待全部配对结束。
- 2026-10-20：V9 优化提示词 1,200 图任务完成，7,800 对全部审计，6,639 有效票，TrueSkill 输出覆盖 1,200 图并按污染方向缩放至 0–10。主产物位于 `output/vlm_v9_1200_gpuonly_optimized/`；分数是本次图内的模型派生标签，不是人类 ground truth。
- 2026-10-20：完成 V6/V9 1,200 图逐图对照，V6 的 1,000 主样本与独立 200 外部样本分层分析；覆盖 1,200/1,200，分别 Spearman ρ=0.687/0.580。结果及逐图 rank shift 产物在 `output/vlms_v6_v9_score_comparison_1200/`。
- 2026-10-20：完成 V9 ViT 1,000/200 图像级留出实验；从原始预训练 DINOv3 权重开始，15/15 内部城市折及三种子全量拟合完成，随后对最后 200 张仅评估一次。留出 Spearman ρ=0.5482、Pearson r=0.5919、MAE=1.0531；报告含 V9 pairwise 图标签跨分区共享信息的限制，产物在 `output/vit_vp_v9_holdout_1000_200/`。
- 2026-10-20：完成 V9 ViT 900/300 城市隔离实验；按整城留出 Madrid、Prague 及四个外部城市，900 张来自其余 18 个原始城市；原始 DINOv3 权重起训，固定 16 epochs、三种子集成。总体测试 Spearman ρ=0.6142、Pearson r=0.6464；外部 200 张子组 Spearman ρ=0.5513、Pearson r=0.5929。结果在 `output/vit_vp_v9_holdout_900_300/`。
- 2026-10-20：按用户要求以新目录从原始 DINOv3 checkpoint 完整重跑相同 900/300 last-two-block 微调，不续用既有微调权重；指标与首次运行基本一致。结果在 `output/vit_vp_v9_holdout_900_300_fresh/`。若后续要求全 12 block 解冻，应视为不同训练协议。
- 2026-10-20：用户要求将 LoRA 设计保存为后续方案。已在 `VIT_VP_EXPERIMENT_PLAN.md` 11.3 记录 LoRA-final-two Q/V 配置、900 张训练集 3×5 city OOF 对照、测试集重用限制和未安装 PEFT 状态；不影响当前 full last-two-block CV。
- 2026-10-20：900/300 与 1,000/200 相同方法的补充 CV 完成：900 张开发图 3×5 city OOF 共 2,700 行，最终全 900 三种子模型已拟合；对 300 张六城留出集评估一次。OOF 三重复均值 MAE 1.1304、Spearman ρ 0.6527；测试 MAE 1.0683、Spearman ρ 0.6143。详情 `output/vit_vp_v9_holdout_900_300_cv/REPORT.md`。测试集曾用于前一轮固定配置结果，后续不能当作全新盲测。
- 2026-10-20：生成并更新本周 ViT→VP 进展报告 `WEEKLY_VIT_PROGRESS_2026-10-20.md`，汇总模型设计与部署、V6/V9 训练评估、外部一致性和 900/300 OOF/测试最终结果；LoRA 明确标为尚未执行。

## 学校 HPC Q10 任务

当前 HPC 任务焦点：**只运行 Qwen2.5-VL-7B-Instruct + V8 提示词 + 1,000 张图片/6,500 对**；用户明确暂不做其他模型项目。HPC 项目路径为 `/share/home/sgxcw3/GUVP_pairwise_ranking`，操作方式是直接修改该现有目录，不克隆 GitHub。

### 已核实的 Q10 环境与数据

- 用户可使用的分区只有 `Q10`。探测结果（2026-10-19）：Slurm 23.11.10；节点 `node31`；`gpu:l20:8`；64 CPU、512000 MB RAM；分区最长 21 天；账户关联 `sgxcw3`。当时节点 8 张 GPU 均已分配。
- HPC 私有配置 `jobs/q10.env`：`Q10_PARTITION=Q10`、`Q10_GRES=gpu:l20:1`、8 CPU、32G RAM、`Q10_TIME=13:00:00`、`Q10_ACCOUNT=sgxcw3`、`HPC_MODULE=none`、`CONDA_ENV_NAME=guvp-vlm`，Python 路径 `/share/home/sgxcw3/miniforge3/envs/guvp-vlm/bin/python`。
- 已核实环境：Python 3.11.17、PyTorch 2.10.0+cu128、Transformers 5.20.1、bitsandbytes 0.50.2、Accelerate 1.15.0、Pillow 13.0.0。登录节点 `torch.cuda.is_available()` 为 False 是预期现象；需等计算节点分配 GPU 后验证实际 CUDA。
- `Qwen/Qwen2.5-VL-7B-Instruct` 权重已在 HPC HF 缓存中，snapshot `cc594898137f460bfe9f0759e9844b3ce807cfb5`；本次提交前以 `snapshot_download(..., local_files_only=True)` 验证成功。
- HPC 数据检查通过：图片 1,000 张可解析，manifest 1,000 行，唯一配对 6,500 对，每图参与 13 对。正式预检通过；提示词版本 `vp-definition-score-v8`，SHA-256 `718e5c4dac829a70e4eb1dab07743a0c7869b3b90ebda6b23b7b464c205acf5b`，方向 `lower_is_cleaner`，总方向采样 39,000 次。
- 正式输出在提交前不存在：`output/vlm_expansion_1000_definition_v8/pair_audit.csv`、`vlm_pairwise_votes.csv`。

### 作业配置、提交与当前状态

- 正式脚本：`jobs/run_qwen25_vl7b_v8_expansion_1000.sbatch`。资源请求为 1 张 `gpu:l20`、8 CPU、32G RAM、13 小时。推理参数：NF4 4-bit + double quantization，支持时 bfloat16，SDPA，`max_pixels=401408`，MEC 每位置 3 次、`--mec-batch-size 3`、temperature 1.0、最多 192 新 token、seed 42；batch 3 时移除了不兼容的 prefix cache。
- 旧任务 **350491** 原在 Q5、通用 `gpu:1`、1 天，处于 `PartitionConfig`；用户于 2026-10-19 执行 `scancel 350491`，随后确认已离开队列。
- 提交前已在 HPC 完成：配置断言、`bash -n`、Python `py_compile`、图片/配对解析与覆盖检查、正式 preflight、权重缓存检查、输出空目录检查；全部通过。`sbatch --test-only` 返回的 353414 只是测试编号，不是正式任务。
- 正式任务 **353415** 已于 2026-10-20 14:31 立即失败（elapsed 0、exit 1）。日志显示它从 `/var/spool/slurm/d/jobs/lib/q10_python.sh` 加载辅助脚本；根因是脚本依据 staged `BASH_SOURCE` 推算项目路径，而 Slurm 实际把脚本放在 `/var/spool/slurm/...`。HPC 项目中的 `jobs/lib/q10_python.sh` 实际存在，且 SHA 与本地相同，并非缺少上传。
- 已修正 V8 1000 sbatch 路径解析，令 `jobs/submit_q10.sh` 导出绝对 `PROJECT_DIR`；直接 `sbatch` 时也采用 `SLURM_SUBMIT_DIR` / 已知 HPC 项目路径。HPC 文件已由用户上传并核对 SHA：`run_qwen25_vl7b_v8_expansion_1000.sbatch`=`a017450feb6aa83ccbb81ad190da95ffdef1a7fb9c4a87425dac000c8d869ae9`，`submit_q10.sh`=`f016abcfa5c5ebf91c6d267748ea9309834b17cfbef5077dc7a7949cf4d96f39`。Bash 语法检查与 Q10 `sbatch --test-only` 均通过。
- 正式作业 **355992** 已于 2026-10-21 02:48:15 至 14:33:43 完成，Slurm `COMPLETED`、ExitCode `0:0`、耗时 11:45:28。日志确认 6,500/6,500 对、39,000 个 MEC 方向样本全部完成；5,504 张有效校准票，996 对平局/无效，1,000 张 perception score 均已输出。产物行数：audit 6,501、votes 5,505、scores 1,001（含表头）。`timing.json` 总 wall 42,302 秒、generate 40,925 秒、峰值 CUDA allocated 6.31 GiB。用户随后提出 GPU-only 要求；该任务脚本当时没有 `--gpu-only`，且默认使用 `device_map="auto"`，因此不得推断模型完全在 GPU 上执行。可在 HPC 用 `awk -F, 'NR==1{for(i=1;i<=NF;i++)if($i=="cpu_offload")c=i;next} NR>1{n++;if($(c)=="true")t++} END{printf "rows=%d cpu_offload_true=%d\n",n,t}' output/vlm_expansion_1000_definition_v8/pair_audit.csv` 检查审计列，但这只记录配置 flag，不足以证明每层最终放置；旧运行的确切设备映射未保存，无法事后严格核实。

Q10 操作背景见 [`jobs/Q10_SETUP.md`](jobs/Q10_SETUP.md)，但其中早期“尚未探测/未提交”和临时资源参数描述已过期；以本节当前 HPC 实测和任务状态为准。下一步继续检查 353415 最新状态；任务启动后核验 GPU 可见性、模型加载、batch 3 显存和配对进度。不要把 Slurm 预计启动时间当作实际运行或完成时间。

### HPC 10,000 图 V8 VLM 流程（2026-10-29，跨图片对 batch=10 / 3 天配置已准备，待用户上传）

- 用户要求在 Q10 单 GPU 上基于 135 城×1,000 图数据抽取 20 城×500 图，使用 V8 prompt 完成成对 VLM 评分和 TrueSkill/Q-score；最新明确每对仍保持 6 次判断（AB/BA 各 MEC=3），通过跨图片对 batching 提升吞吐，申请 3 天，不在本地小显存 GPU 做基准。
- 代码位于 `hpc_vlm_10k/`：数据子集准备、20 城配对图、对照逐对运行与跨图片对 batch=10 的 100 对吞吐/显存 pilot、70 小时估时门槛、V8 运行脚本及 3 天 Slurm 作业模板。配对图为每图 6 条同城边+7 条跨城边，共 65,000 对；每对仍是 AB/BA 各 MEC=3，总生成数维持 390,000。默认名单沿用现有主实验 20 城，但来源清单无 Belgrade，现用 Zagreb 替换。
- 运行使用 `prompts/vp_pairwise_definition_v8.txt`、Qwen2.5-VL-7B-Instruct、`lower_is_cleaner`、MEC=3；跨 pair batch=10 的速度将由 Q10 pilot 实测，不用先前 MEC=3 单 pair 吞吐直接推断。
- 新 job 复用 `jobs/submit_q10.sh` 和 `jobs/lib/q10_python.sh`，不覆盖 HPC 私有 `jobs/q10.env`。最新 3 天模板为 `hpc_vlm_10k/submit_3day_1gpu.sbatch`；提交前需在 HPC 私有配置中将 `Q10_TIME=3-00:00:00`，然后执行 `--check`。模板资源为单张 `gpu:l20`、8 CPU、32G RAM。历史作业 376115/376118/376123/376126 的失败原因及修复见前版本记录；用户随后报告作业 376132 完成 batch=1/3 pilot，batch=3 实测速率约 1.992 倍，但全量 65,000 对估时 115.2 小时，46 小时门槛拒绝启动全量。
- 当前本地代码已适配 MEC=3 与 `pair-batch-size=10`：pilot 用固定 100 对对比逐对和跨图片对批处理，并记录并行 pilot 峰值 CUDA allocated；估时高于 70 小时则停止全量。全量结果写入独立目录 `output/vlm_hpc_10k_v8_pairbatch10_mec3/`。已更新根目录 `vlm_pairwise.py`，需与整个 `hpc_vlm_10k/` 一并上传；代码未上传、未提交，交接入口：`hpc_vlm_10k/README_CN.md`。
- 2026-10-30：本地尝试 SSH 至 Q10 登录地址 `10.179.1.20` 并查询 Slurm 队列及 10k 输出目录，但连接超时；当前工作区没有该作业的 job ID 或远程日志，因此不能确认用户之后是否已上传并提交。需从学校网络/VPN 重试远程查询后再更新作业状态。

## GPU-only 项目约束（2026-10-22）

- 用户明确要求项目限制为 GPU-only。VLM/ViT 的神经网络训练、推理与生成必须运行在 CUDA 上；CPU offload、CPU fallback 和未经验证的 `device_map=auto` 禁止。CUDA 不可用或模型无法完整放入 GPU 时应立即失败。图片解码、预处理、磁盘 I/O 和 sklearn 等非神经网络统计仍可用 CPU。
- 已将 GPU-only 作为后续项目硬约束写入 `AGENTS.md`，并更新 VLM 共用入口、A/B 审计入口、ViT 模型入口及 Qwen3/V8 HPC runners。Qwen 模型加载后会检查 `hf_device_map`；显存不足时需要申请/选择更大 GPU，不能启用 CPU offload。
- 本机工作区改动尚未同步到学校 HPC。尤其更新过的 `jobs/run_qwen25_vl7b_v8_expansion_1000.sbatch` 需在下一次提交前同步；已完成的作业 355992 无法追溯性改变设备放置。

## 当前 V8 1,200 图 VLM 成对评分（2026-10-22，已完成）

- 用户要求复用 V9 的 1,200 图 comparison + TrueSkill 流程，将提示词替换为现有 `prompts/vp_pairwise_definition_v8.txt`；不运行 ViT。为隔离提示词差异，复用 V9 的 1,200 张图片、固定连通 13-regular 比较图和相同参数。
- 正式运行脚本：`scripts/run_vlm_v8_1200_and_score.sh`；输出：`output/vlm_v8_1200_gpuonly/`。提示版本 `vp-definition-score-v8`，strip 后 SHA-256 `718e5c4dac829a70e4eb1dab07743a0c7869b3b90ebda6b23b7b464c205acf5b`。Qwen2.5-VL-7B-Instruct，MEC=3，batch=1，prefix cache，max_pixels=401408，temperature=1，max_new_tokens=192，seed=42，NF4 double quantization + BF16。
- 用户明确要求禁止 CPU 参与推理。当前 `vlm_pairwise.py --gpu-only` 将 Qwen2.5-VL 的视觉、embedding、语言层、norm/rotary 和 lm_head 显式映射至 CUDA，`cpu_offload=false`；不得添加 CPU offload。当前正式进程已成功加载权重并在 RTX 5060 上生成，显存占用约 7.3 GiB（含桌面进程）。
- 正式比较于 2026-10-21 约 00:20 启动，2026-10-22 03:23 完成。审计覆盖 7,800/7,800 对、46,800 个方向样本；得到 7,196 张校准票，230 对为校准平局、374 对因 AB/BA 解析无效而排除。TrueSkill 分数覆盖全部 1,200 张图片；每图参与比较 8–13 次，中位数 12。真实视觉污染分数 `visual_pollution_score_0_10` 范围 0–10，均值 4.8486、SD 2.2380。
- 运行总耗时 97,501 秒（约 27.08 小时），生成阶段 96,319 秒，峰值 CUDA allocated 5.88 GiB；RTX 5060 全程 GPU-only，`cpu_offload=false`。Q-score 与 TrueSkill 在同一批投票上的聚合相关为 Pearson r=0.9834、Spearman ρ=0.9840；这不是独立验证。主产物在 `output/vlm_v8_1200_gpuonly/`：`pair_audit.csv`、`vlm_pairwise_votes.csv`、`perception_scores.csv`、`timing.json`、`ranking_summary.json` 和分布图。
- 与 V9 共用同一 1,200 张图及 7,800 对图，因此可做配对提示词结果比较；V8 与 V9 分数仍是各自比较图内的模型派生相对标签，不是人工真值。首次 auto-map 启动失败时产生的仅表头文件留在 `output/vlm_v8_1200_gpuonly/startup_attempts/`，不属于正式结果。

## V8 标签上的 ViT 原始权重微调（2026-10-22—24，交叉验证与部署拟合已完成）

- 用户要求沿用既有城市分组评估流程、从原始 DINOv3 模型开始微调。因最新标签是 V8 1,200 图评分，本次固定目标为 `output/vlm_v8_1200_gpuonly/perception_scores.csv` 的 0–10 VP 分数，不加载任何 V6/V9 微调权重。24 城各 50 图，来源 Mapillary 912、KartaView 288；逐图解码及 SHA-256 检查通过，1,200 个图像内容哈希唯一。数据审核、标签来源、固定 split 见 `output/vit_vp_v8_1200_citycv/`。
- 外层：种子 42/137/2026 各做 5 折城市留出；因 24 城不能均分，单折留出 4 或 5 城（200 或 250 张），剩余 19 或 20 城。内层对训练城市做 4 折。划分已固定，保存于 `splits/unseen_city_outer.csv`、`unseen_city_inner.csv`；每张图在每次重复中恰好进入一次 OOF。
- 训练模型：DINOv3 ViT-B/16 LVD-1689M 原始 checkpoint SHA-256 `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`；冻结 blocks 0–9，仅微调 blocks 10–11 和 `768→128→1` patch-mean MLP 头。内层选择 384/512 长边和 backbone LR `{1e-6,3e-6,1e-5}`，最大 60 epoch、patience 20；外层按选中配置和内层最优 epoch 中位数，以 seeds 42/137/2026 重训。
- 前缀缓存以 RTX 5060 CUDA 生成：1,200 图两种分辨率共耗时 111.4 秒，384/512 文件大小分别约 0.80/1.40 GiB。单折 profile 仅用 CUDA，700 张训练、250 张验证，最佳 epoch 45；耗时 105.45 秒，峰值 CUDA allocated 1.48 GiB。按每个候选约 105 秒粗估，360 个内层候选拟合约 10.5 小时，另加 45 个外层三种子重训；正式训练吞吐需按进度更新。
- 嵌套城市 CV 已完成：15/15 外折选型、3,600/3,600 OOF 行。三次重复 OOF 的 Spearman 为 0.8040、0.8060、0.8060（均值 0.8053）；MAE 为 1.0492、1.0435、1.0519（均值 1.0482）。这些是 ViT 预测与 V8 Qwen/TrueSkill 标签的一致性估计，不是人工感知效度。
- 2026-10-24 在 RTX 5060 完成全 1,200 图部署拟合：512 长边（15 折中 13 折选择）、backbone LR `1e-5`、head LR `1e-4`、15 epochs、seeds 42/137/2026。权重和 `model.json` 在 `output/vit_vp_v8_1200_citycv/deployment/finetuned_last2_v8/`；训练拟合不作为泛化性能估计。三种子算术平均为部署预测规则。推理输入复用 `extract_features.preprocess`：EXIF 转正、RGB、保持纵横比、长边 512、尺寸取最近的 16 倍数、Pillow bicubic、ImageNet 均值/标准差，patch mean 排除 CLS 与四个 register tokens。
- V8 全局标签由同一张 1,200 图比较图产生，因此 ViT 城市 CV 隔离未隔离教师标签信息；该限制和模型派生标签属性在任何后续解释中均需保留。

## OECD 欧洲 50 城 Mapillary × V8 ViT 初步分析（2026-10-24，已完成）

- 按用户委托完成 50 个欧洲城市抽样，每城目标 200 张街景，总计 10,000 张；全部 50 城均匹配 OECD 工作簿中的唯一地区行/地区代码。Mapillary 本机 token 配置有效，未暴露 token；图片倾向城市中心 6 km 范围内非全景街道图，每个拍摄序列至多一张，空间网格轮询。不可用、解码损坏和重复内容均做同城替补。最终逐张完整解码通过；Mapillary ID、sequence 和 SHA-256 各 10,000 个唯一。审计与替换记录保存在外置盘 `/media/colin/白/GUVP_archive/oecd_europe_50city_10000/`；manifest 含逐图 Mapillary 图片页链接，若展示/再分发需按 Mapillary CC BY-SA 规则提供可见 attribution。
- 用最新 V8 部署模型三种子（42/137/2026）完成 10,000 图 CUDA 推理，输出每 seed 和等权 ensemble 分数。输入预处理直接复用 `vit_vp/extract_features.preprocess`：EXIF 转正、RGB、长边 512、最近 16 倍数、bicubic、ImageNet normalize，与训练保持一致。主要城市分数为约 1 km 占用网格均值的等权平均；另保留 200 图直接均值敏感性结果。
- 完成 11 个 OECD 主题 Pearson/Spearman 和按国家聚类 5,000 次 bootstrap CI。每主题实际 N=47–50（原表 N/A 按缺失处理）；派生 11 项等权均值只按 46 个完整城市计算，不是官方 OECD composite。总体趋势多为负相关，住房 Pearson r=-0.354/Spearman ρ=-0.290，派生均值 Pearson r=-0.448/Spearman ρ=-0.323；国家聚类区间较宽。全部相关和区间见 `oecd_analysis/correlations.csv`，完整中文报告 `REPORT.md`。
- 解释限制：约 0.805 的 V8 OOF Spearman 是 ViT 对同源 Qwen/TrueSkill 标签的一致性，不是人类感知效度；OECD 城市相关属探索性生态分析，不能证明模型测得真实污染或因果关系。Mapillary 是街景来源，发布/使用需保留其 attribution。
- 工期实测：10,000 张网络下载主任务约 25 分钟，另有不可用/坏图/重复图排查与 67 个替换候选，之后做全量完整解码和哈希审计；RTX 5060 三种子 10,000 图推理约 6 分钟；50 城、11 项、5,000 次国家聚类 bootstrap 分析约数十秒。端到端（含失败排查、替换、复审）约一小时。

记录：2026-10-24｜50 城 10k Mapillary 抽样、最终完整性/OECD 匹配、V8 三种子推理、11 主题相关性分析完成｜V8 全 1,200 图部署模型，512 长边预处理｜外置盘 `oecd_europe_50city_10000/`；模型脚本 `vit_vp/score_oecd_50city_images_v8.py`，相关脚本 `vit_vp/analyze_oecd_50city_vp_correlation.py`｜10k 图片通过完整解码/唯一哈希；50 OECD rows exact｜已完成｜若后续用于正式结论，先补盲法人类评分与抽样敏感性分析。

## OECD 欧洲 50 城扩至 700 张/城样本量敏感性（2026-10-24，已完成）

- 用户要求在原 50 城数据上每城新增 500 张，最终每城 700 张/共 35,000 张。原 10,000 张保留，新增 Mapillary ID/拍摄序列均与原样本不重叠；沿用同一非全景、城市中心半径、空间网格轮询规则。6 km 内候选不足时仅对 Tampere 199 张和 Geneva 147 张扩大到 8/10 km，详见 `supplement_500/combined_sampling_audit.json`。
- 新增下载 25,000 张中 39 张不可用/解码失败；全内容哈希发现 303 张与其他图片重复。均通过同城且序列不重叠的候选替补。最终 35,000 张全量完整解码通过；ID、sequence、内容 hash 均 35,000 个唯一；50 个 OECD 地区代码准确匹配。主图目录、清单与审计：`/media/colin/白/GUVP_archive/oecd_europe_50city_10000/images_manifest_700.csv`、`audit_700.json`、`image_integrity_700.csv`。
- 使用已拟合的 V8 三种子模型对全部 35,000 张 CUDA 推理，`image_vp_predictions_700.csv`。严格复用 V8 512 长边预处理，没有重新训练。
- 700 张/城主分数仍为约 1 km 占用网格均值的等权平均，OECD 分析为 50 城/26 国，按国家聚类 bootstrap。700 张下官方主题 Spearman 较强的为住房 −0.408、环境 −0.339、社区 −0.312；生活满意度 −0.287。原 200 张最强为生活满意度 −0.299、住房 −0.290、社区 −0.262。主题系数有变化，多数配对 country-bootstrap 的 delta CI 仍含 0；11 项等权综合仍是非官方派生分数，使用 46 城 complete cases。
- 城市 score 排名在 200 vs 700 的 Spearman ρ=0.7748；城市分数变化绝对值中位数 0.154、90 分位 0.742，排名位移中位数 5.5 位、平均 7 位、最大 38 位。新增样本提高了空间覆盖（平均占用 1 km cells 从 6.86 到 17.54）。500 次城市内网格/图片层级 bootstrap 得到 700/200 的主题相关 rho 标准差比值均值 0.787（平均降低约 21.3%），各主题约下降 17%–25%。这是对抽样空间不确定性的条件敏感性，不是人类效度或独立 OECD 置信区间。
- 解释：较大样本改善影像抽样引起的城市分数波动，但部分城市和城市排名仍有较大变化；OECD 相关估计随样本改变。图片数提升没有增加 50 城/26 国的独立样本数。不得将这些结果称为对真实视觉污染的验证；V8 OOF ≈0.805 仍是模型对同源 Qwen/TrueSkill 标签的预测一致性。
- 报告：外置盘 `REPORT_200_vs_700.md`；相关产物在 `oecd_analysis_700/` 与 `sample_size_comparison/`。本地运行脚本：`vit_vp/finalize_oecd_50city_700_sample.py`、`vit_vp/compare_oecd_200_vs_700_sample_size.py`、`vit_vp/bootstrap_oecd_city_score_stability.py`；采样和下载脚本支持补样、排除已有序列及设定 supplemental count。

记录：2026-10-24｜50 城增至 700 张/城，补样、全量审核、V8 推理、OECD 相关与 200/700 稳定性 bootstrap 完成｜V8 3 seed，训练一致 512 edge｜`oecd_europe_50city_10000/`｜35,000 张全解码、ID/序列/hash 唯一；城市排序 Spearman 0.775；空间 bootstrap SD 平均下降 21.3%｜完成｜下一步如需强结论，新增独立城市样本或盲法人类标签；仅增加同城图片不能提高城市级独立 N。

## OECD 欧洲扩展至 250 候选城市、700 张/城（2026-10-25，已完成）

- 按用户要求继续在 Linux 对最多 250 个候选欧洲城市做 Mapillary 街景抽样，最终只保留可达到 700 张唯一、完整解码图片的城市。250 个候选中 103 个新增城市在候选预检阶段不足 700 张；下载、解码、内容去重及同城替补后再剔除 12 个无法达标的新增城市。最终保留原 50 城及 85 个新增城市，共 135 城×700=94,500 张，覆盖 132 个唯一 OECD 地区及 28 国。最终所有 UUID、Mapillary 图片 ID、拍摄序列、SHA-256 唯一；全部图像通过解码审计。外置盘清单 `images_manifest_expanded_700.csv`，审计 `audit_expanded_700.json`，完整中文报告 `REPORT_expanded_700.md`。
- 使用最新 V8 全 1,200 图拟合部署模型（DINOv3 ViT-B/16、last-two-block fine-tune、seeds 42/137/2026 等权集成）打分，不重新训练。所有输入遵从部署预处理，长边 512、保持纵横比、最近 16 倍数、bicubic、ImageNet normalize。最终预测 94,500/94,500 与 manifest UUID 精确匹配，均为有限值。预测表为 `image_vp_predictions_expanded_700.csv`。
- 完成 OECD 区域唯一行相关分析：城市先按约 1 km 占用网格等权平均，再将同一 OECD 地区多个城市等权平均；敏感性方法为每城 700 张直接算术平均。按国家聚类 bootstrap 5,000 次。主分析住房 Spearman ρ=-0.435（95% CI [-0.549,-0.312]），环境 ρ=-0.350（[-0.496,-0.190]）；其余主题及 Pearson/Spearman 结果见 `oecd_analysis_expanded_700/correlations.csv`。相关性为探索性地区生态关联，不代表模型对人类感知效度或因果证据；模型 OOF≈0.805 仍指对同源 Qwen/TrueSkill 标签预测的一致性。
- 产物根目录：`/media/colin/白/GUVP_archive/oecd_europe_50city_10000/`。Mapillary 样本由候选可用性筛选，欧洲城市覆盖不均；图片展示/分享需按 Mapillary 适用规则保留 attribution。
- 用户要求可视化三组规模和 11 个 OECD 主题对比，已生成两张图（PNG、SVG）和绘图数据于 `oecd_correlation_visuals/`，复现脚本为 `vit_vp/plot_oecd_correlation_scale_comparison.py`。图一展示 11 主题等权派生均值的 Spearman ρ 与国家聚类 CI；图二逐主题展示三组估计与 CI。扩展实验以 OECD 地区为观测单位，前两项以城市为单位；图中和说明明确这一口径变化，避免将系数变化简单解释为增加每城图片数量的效果。

记录：2026-10-25｜250 候选扩展样本筛选、下载、替补、完整性审计、V8 推理和 OECD 相关分析完成｜135 城×700、V8 3-seed、512 edge｜外置盘 `oecd_europe_50city_10000/`｜94,500 图全部完整且唯一；132 OECD 地区关联完成｜完成｜更强效度结论仍需独立盲法人类标签及更有代表性的城市采样。

## OECD 欧洲扩展至 1,000 张/城（2026-10-25，已完成）

- 按用户要求保留完整 135 城，不因 Mapillary 候选少而剔除城市。在 135×700 基线基础上，每城新增 300 张，最终 135,000 张，135 城全部恰好 1,000 张，映射至 132 个 OECD 地区、28 国。最终 UUID、Mapillary ID、capture sequence、SHA-256 全局唯一，所有文件可完整解码。清单 `images_manifest_expanded_1000.csv`，完整性 `image_integrity_expanded_1000.csv`、`audit_expanded_1000.json`，报告 `REPORT_expanded_1000.md`。
- 新增图优先取 6 km 城市中心范围道路街景；6km、8km、10km、12km 和 Geneva 的 13.5km 样本经补采与内容去重，确保各城均达标。最终新增 40,500 张中，6km 35,596 张、8km 862 张、10km 3,554 张、12km 456 张、13.5km 32 张。取样规则为非全景、质量分可用时≥0.25、每采集序列至多一张、约 1km 网格间随机轮询。半径扩展会纳入部分外围街区，应视为方法异质性。
- 使用 V8 全 1,200 图拟合部署模型，不重训。三个种子（42/137/2026）算术集成；V8 预处理与训练一致：EXIF、RGB、长边512、保持纵横比、最近16像素倍数、bicubic、ImageNet normalize。94,500 张旧分数复用，只对新增40,500张推理；最终预测 135,000/135,000 UUID 精确覆盖，均有限，长边均512。预测文件 `image_vp_predictions_expanded_1000.csv`。
- OECD 关联按约1km占用网格等权→城市等权→同一 OECD 地区多城等权，按国家聚类 bootstrap 5,000 次。主分析住房 Spearman ρ=-0.431（95% CI [-0.553,-0.307]），环境 ρ=-0.369（[-0.509,-0.213]），11主题等权派生均值 ρ=-0.148（[-0.353,0.085]）。135×700 对应派生均值 ρ=-0.157（[-0.338,0.068]）；增加到1,000图/城后估计仅小幅变化，区间高度重叠。见 `oecd_analysis_expanded_1000/` 和 `REPORT_expanded_1000.md`。结果是探索性地区生态相关，不是图像级效度或因果证据。
- 四组样本规模新图为 `oecd_correlation_visuals/01_derived_index_four_scales.png`、`02_oecd_11_themes_four_scales.png`（另有 SVG）；原三组图保留。复现图表脚本 `vit_vp/plot_oecd_correlation_scale_comparison.py` 已更新为四组。最终组装脚本 `vit_vp/finalize_oecd_135city_1000.py`。

记录：2026-10-25｜135 城×1,000 图/城补样、严格去重、最终组装、V8 推理、OECD 相关和四组图表完成｜部署 V8 3-seed，512 edge｜外置盘 `oecd_europe_50city_10000/`｜135,000 唯一有效图，132 OECD 地区｜完成｜更强模型效度结论仍需独立盲法人类标签；135×700 与135×1000的差异不应单独解释为图片数量效应。

- 2026-11-17：按用户请求，对相同135城×1,000图的Qwen2.5+ViT及Qwen3+ViT逐图结果按image_id一一配对，并以归档SHA-256清单确认图像内容一致。城市分数为每城1,000图等权算术均值。城市均值Spearman 0.9512、Pearson 0.9517；Qwen3−Qwen2.5城市均值平均差+0.172、城市间平均绝对差0.253；名次绝对变化中位数7位、均值9.02位、最大37位。逐城表 `output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/city_mean_comparison.csv`，报告 `CITY_MEAN_COMPARISON.md`。仅为两套教师派生模型的预测差异，非人类效度；10k训练图均包含在比较队列中。

- 2026-11-17：按用户要求生成并归档城市 VP 排名图及 Qwen2.5/Qwen3 城市间一致性图。实际核实 135 城 ViT 数据为 135,000 张（135×1,000，非 13,500），两模型 image_id、城市和国家一一对应；每城图像等权均值。两模型城市均值 Pearson r=0.9517、Spearman ρ=0.9512、Kendall τ=0.8160；名次绝对变化中位数 7、平均 9.02、最大 37。排名图含线性趋势，已标注趋势是由均值排序定义而来的描述结果。
- 同步基于 Qwen2.5-VL 与 Qwen3-VL 各自 V8 的 10k 逐图模型派生分数及 manifest（UUID 完整一对一匹配；20 城×500）计算城市均值对照：城市均值 Pearson r=0.8132、Spearman ρ=0.8331，排名 Kendall τ=0.6316；名次变化中位数 3、平均 2.70、最大 7。两分数各自归一化，不代表人类真值或可互换尺度。
- 图、CSV、SHA-256、方法及解释边界日志均位于 `output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/ranking_comparison_figures/`，主日志 `VP_CITY_RANKING_FIGURE_LOG.md`，复现脚本 `vit_vp/make_vp_ranking_comparison_figures.py`。四幅图各有 PNG 300 dpi、PDF、SVG；PDF 碰撞审计和 5pt 文字审计均通过，完成最终图像目视检查。仅为同源模型/标签间的一致性；135城评分集含训练图，不能作为独立人类效度验证。

- 2026-11-17：按用户对两张 135 城排名图的反馈完成修订，VP 均值不变；横轴文字明确 rank 1（VP最高）到 rank 135（VP最低），从左至右。对前20名和后20名分别按距OLS线的绝对垂直残差选3城，用不同颜色、大点及名称突出。Qwen3高/低组分别 Athens/Naples/Sofia 与 Goes/Jelgava/Paide；Qwen2.5分别 Naples/Athens/Bucharest 与 Jelgava/Goes/Paide。两图PDF碰撞和文字审计通过；图及城市级拟合残差CSV已更新，修订规则写入 `ranking_comparison_figures/VP_CITY_RANKING_FIGURE_LOG.md`。

- 2026-11-17：按用户反馈修订两张模型间城市均值散点图。每张图按 OLS 垂直残差标注正残差最大的5城与负残差最大的5城，分别用红/蓝色大点、城市名和引导线表示；VP值和拟合/相关统计不变。135城标注 Perugia、Athens、Glasgow、Kozani、Thessaloniki / Prague、Stockholm、Florence、Vienna、Lille；20城标注 Berlin、Brussels、Zagreb、Tallinn、Edinburgh / Stockholm、Prague、Munich、Rome、Paris。图源数据残差 CSV 与更新图已置于 `ranking_comparison_figures/`，两张 PDF 碰撞审计与文字尺寸审计通过并完成人工目视复核。

- 2026-11-17：按用户要求将最新 142 城×1,000 图结果替代此前两张 135 城 ViT 排名图。Qwen2.5 合并表筛出 142 个每城恰有 1,000 图的城市；Qwen3 新表按 image_id 完全一对一匹配，142,000 张 SHA-256 全核验：135,000 条继承此前已核验的 Qwen3 135 城哈希，新增 7,000 条与白盘 Mapillary 下载审计 SQLite 的 UUID/SHA-256 匹配。三张更新图、CSV、输入哈希/指标 JSON 和复现脚本位于 `output/vit_vp_qwen3_10k_v8_20261116/score_142city_qwen3/ranking_comparison_figures_142city/` 与 `vit_vp/make_vp_ranking_comparison_142city.py`；每模型排名图高低端各突出三个最大拟合残差城市，另有两模型城市均值一致性图并标注拟合线正/负残差各五城。142 城城市均值相关：Pearson 0.9543、Spearman 0.9533、Kendall 0.8186；绝对名次变化中位 7、平均 9.32、最大 37。单图 PDF 碰撞与文字尺寸审计均通过，最终 PNG 目视检查完成。排名拟合是描述性结果；预测来自各自教师派生 ViT、含 10k 训练图，非人类真值或独立验证。原 135 城产物保留但其日志已标为被取代；20 城 VLM 图未改动。

## 2026-11-24：全球 80 城街景采集试点

- 用户授权按桌面《GUVP_80_City_Street_View_Sampling_Plan.md》开始下载，追加沿街道分布要求。白盘挂载于 /media/colin/白，启动前可用 14,701,166,592 字节（13.69 GiB）。
- 试点为柏林、首尔、日惹，Mapillary 10 km 预检输出在白盘 GUVP_archive/mapillary_global80_pilot/coverage。试点下载入口 vit_vp/download_global80_pilot.py，在约 1 km 网格轮转，限至 OSM 指定街道路段中心线 25 m 内，允许跨多个路段随机抽样，点间至少 50 m，保留道路 ID、等级、匹配距离、下载状态及哈希。旧欧洲完整性清单用于 ID/SHA-256 排重，试点每城上限 12 张。道路等级配额、近重复内容核验、日惹全景转换及正式验收仍待完成。日惹 KartaView 中心点单次公开查询返回空列表，整包迷你版 85 GB，须继续找逐景入口。沿街规则同步至桌面采样方案和项目代码。
- 继续执行：以独立会话启动柏林、首尔、日惹实时预检；首尔 961、日惹 14,345 条候选序列，瓦片均成功。北京历史清单按 10 km 裁得 578 条，Overpass 限流后使用 OSM Map API 的北京中心局部快照（174 条符合等级的 ways）启动真实下载。该局部快照仅作试点。下载日志 street_download.log，逐图 pilot_street_download_audit.csv。
- 北京局部试点完成 12 张，分布在 10 个 OSM ways。逐图解码、SHA-256 和道路中心线距离≤25 m 已复核，平均 116,507 字节。正式样本仍须完成全城道路覆盖、画面及近重复核验；柏林预检及后续试点调度仍运行。
- 正式下载已启动调度（PID 41616），白盘独立目录 GUVP_archive/mapillary_global80。三城实时瓦片均完整，柏林 77,640、首尔 961、日惹 14,345 条候选序列。Overpass 返回 429，柏林改从 Geofabrik 区域 PBF 提取道路几何；后续对首尔、日惹、北京尝试正式道路查询。入口 vit_vp/download_global80_pilot.py --target 250，初始道路配额 trunk/primary 100 和其余允许道路 150，持续写入 download_audit.csv；沿街、最小点距、旧欧洲/中美/东京清单 ID 和 SHA-256 约束启用。已下载文件仍需内容、近重复、许可署名及城市正式验收。
- 柏林正式下载 250/250（100+150），文件与清单对应。按用户要求将其余 79 城加入可续跑队列（flock PID 193000，队列入口 vit_vp/run_global80_download.py），正式目录已写入 80 城名录及工作进度。3 城并行覆盖预检，单进程依次匹配道路和下载，若单城失败则继续，部分城市采用 Geofabrik 区域提取作路网来源。百度官方全景静态图 panorama/v2 北京试请求已发出，环境未发现 AK，返回业务状态 500 / AK 参数无效，未取得图像。百度官方当前文档要求高级权限，研究批量离线留存需核实授权。
- 百度地图首页 HTTP 200，初始 HTML 只有 1 个 img 标签，0 个绝对 HTTP(S) src，用户给出的 BeautifulSoup 示例在该页面产出 0 图。检查批次发现 pyosmium 无法识别 .pbf.part 扩展，已改成 .part.osm.pbf，并以相同 flock 排队自动重试，防止同时写审计。
- 队列状态复核：25 城覆盖预检成功，正式图仍只有柏林 250。剩余城市主要因道路查询 HTTP 429 未开始下载。另修复多词城市候选文件应使用下划线的问题，后续子进程和排队重试均读取修复。
- 核查发现影像预检持续前进，正式图片卡在 Overpass 429。已停止旧队列（未在写图），修复后的队列 PID 207811 已取得锁，并实际启动首尔 Geofabrik 提取下载。扩展区域快照映射，限流期间跳过无本地道路快照的城市，候选少于 250 时记录需其他图源并继续。道路筛选阈值与正式目标保持。
- 2026-11-25 续跑前正式清单 4,437 张/18 城（16 城满额），80 城覆盖预检（79 完整、1 部分）。阿比让 56 主干+150 其他，突尼斯市 81 主干+150 其他。按采样方案允许的城市级调整，主干候选耗尽后两城其他街道配额分别上调至 194、169，保持道路几何匹配、50 m 点距和旧图排重。按 Geofabrik 当前索引为 55 个城市补充或更新提取地址（布拉格改用 Praha 等），启动续跑 flock PID 1153245，优先两城补齐，再处理布拉格等城；无路网、候选不足或提取失败的城市记录后推进后续城市。下载未等同于样本验收。
- 2026-11-25 12:24 核对 19 城 4,733 张（18 城满额，阿比让和突尼斯已补齐，布拉格 233）。布拉格子进程 PID 1155657 自 08:19 后无新审计，处于内核 D/lock_buffer，SCSI 错误处理和 sda 写回线程亦处于 D；目录扫描随后阻塞。向该子进程发 TERM 请求退出，I/O 等待期间尚未退出；父队列仍在等该子进程。由于所有城市写同一白盘，先恢复磁盘 I/O 才能安全推进下一城。
- 2026-11-25 12:25 复查白盘 sda1 仍挂载但布拉格进程、SCSI 错误处理和写回线程持续 D 状态，旧队列尚无法前进。为推进独立步骤，将北京 Geofabrik 路网下载与提取启动到系统盘 output/global80_road_staging（PID 1576408，staging.log），待白盘恢复后可复用。正式图片仍写白盘，未强制卸载或修复文件系统。
- 用户重新插拔后复核，白盘仍显示原 /dev/sda1 NTFS 挂载，布拉格进程仍 D/lock_buffer。内核出现 xHCI command completion 错误，限时写入与 fsync 探针未成功返回。北京路网已提取完成，保存在系统盘 staging 路径。
- 白盘写入探针及旧布拉格进程仍在内核 I/O 等待，属于设备/文件系统路径故障。已从仍可读取的清单、旧 SQLite 和北京候选制作系统盘暂存输入，使用已提取北京路网及沿街筛选规则，跳过布拉格，启动北京 250 张图片暂存下载（PID 1580594，output/global80_road_staging/image_staging.log）。暂存图片未计入白盘正式总数。对旧队列父进程发退出信号，避免白盘恢复时与北京暂存任务重复下载。恢复后须检查残留文件、核对暂存 SHA/ID 后迁入白盘审计，再续其他城市。
