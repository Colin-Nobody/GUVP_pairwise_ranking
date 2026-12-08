# HPC：20 城 × 500 图 V8 VLM 成对评分

## 固定设计

- 来源数据：`oecd_europe_50city_10000/images_manifest_expanded_1000.csv`、`image_integrity_expanded_1000.csv` 和同目录 `images/`。manifest 中的 `sha256` 字段为空，抽样脚本从 integrity CSV 关联 SHA-256 和解码状态。
- 默认沿用项目原有的 20 城 cohort，每城固定抽样 500 张，共 10,000 张。Belgrade 不在 135 城来源清单中，因此默认名单以 Zagreb 替换 Belgrade；实际使用名单在 `cities_20.txt`，可在准备前修改。
- 每张图片参与 13 对比较：6 对同城、7 对跨城。配对图共 65,000 对且连通。
- VLM：`Qwen/Qwen2.5-VL-7B-Instruct`；提示词固定为项目 `prompts/vp_pairwise_definition_v8.txt`；V8 方向为 `lower_is_cleaner`。
- AB/BA 双位置，每个位置 MEC=3，共 `65,000 × 2 × 3 = 390,000` 次生成。
- 单张 GPU；每个图片对仍做 AB/BA 两个位置、每个位置 MEC=3，共 6 次判断。新增 `--pair-batch-size 10`，一次将 10 个不同图片对送入同一 GPU generation batch；MEC 数量和原标签定义不变。

## 脚本

- `prepare_dataset.py`：在 HPC 上从 135 城总清单中按固定种子抽 20 城各 500 张，并建立相对符号链接，不复制 JPG。
- `make_pairs_10k.py`：构建固定 13 度、含同城与跨城边的连通配对图。
- `run_vlm_10k.sh`：先检查清单与图，再在获配 GPU 上以相同 100 对、MEC=3 比较逐对运行与 pair batch=10，记录吞吐及峰值显存；预计超过 70 小时则停止，不启动全量任务。若估时通过，再用 pair batch=10 完成全量 VLM 和 TrueSkill/Q-score 后处理。
- `submit_3day_1gpu.sbatch`：Q10、Slurm 单节点、单 GPU、3 天作业模板；作业启动后会自动抽样、创建图片链接、生成配对图，再运行 V8 评估。

## 重要配置

作业通过项目既有 `jobs/submit_q10.sh` 提交至 Q10，并读取 HPC 私有配置 `jobs/q10.env`。将该文件中的 `Q10_TIME` 设为 `3-00:00:00`；该私有配置不会由本地覆盖或上传，且需 Q10 允许此时限。GPU GRES、CPU、内存和 Python 环境沿用 Q10 配置（当前项目记录的 L20 写法为 `gpu:l20:1`）。提交前先运行 `--check`；通过后再运行 `--submit`。

此流程依赖包含 `--gpu-only` 参数和 GPU 放置检查的当前 `vlm_pairwise.py`。若启动脚本提示 HPC 核心脚本过旧，从本地同步项目根目录的 `vlm_pairwise.py`；不要移除 `--gpu-only` 参数来规避版本错误。

Slurm 环境要能运行 VLM 依赖并已缓存或可下载 Qwen 权重。项目的旧代码依赖 Transformers 5.x；HPC 的 CUDA/PyTorch/Transformers 版本要先按集群模块核对。不要在本地小显存显卡上跑基准。

## Q10 提交命令

在 HPC 项目根目录先确认当前私有资源配置。已有 `jobs/q10.env` 时，只修改申请时长，保留已核实的 GRES、账户和环境设置：

```bash
nano jobs/q10.env
```

将 `Q10_TIME` 设为 `3-00:00:00`。随后先做 Slurm 预检，通过后再提交：

```bash
jobs/submit_q10.sh --check hpc_vlm_10k/submit_3day_1gpu.sbatch
jobs/submit_q10.sh --submit hpc_vlm_10k/submit_3day_1gpu.sbatch
```

`--submit` 会再次运行 `sbatch --test-only`，然后才正式入队。预检若拒绝 72 小时，不要直接改用 `sbatch` 绕开包装器；按返回的资源限制调整申请。

## 数据准备命令（作业启动后自动执行）

默认城市名单已沿用项目原有 20 城。作业会根据该文件自动生成子集和配对图；如需换城市，在 HPC 提交前编辑 `hpc_vlm_10k/cities_20.txt`。

```bash
python hpc_vlm_10k/prepare_dataset.py \
  --source-manifest oecd_europe_50city_10000/images_manifest_expanded_1000.csv \
  --source-integrity oecd_europe_50city_10000/image_integrity_expanded_1000.csv \
  --source-images oecd_europe_50city_10000/images \
  --cities-file hpc_vlm_10k/cities_20.txt \
  --output-dir data/vlm_hpc_10k --seed 20261028

python hpc_vlm_10k/make_pairs_10k.py \
  --manifest data/vlm_hpc_10k/manifest_10000.csv \
  --output data/vlm_hpc_10k/pairs_10000_13_per_image.csv \
  --seed 20261029
```

最终全量图片目录使用符号链接指回 HPC 中的原始图片；提交前确认总清单及 `images/` 已完整上传。

## 估算

估时以同一 MEC=3 配置对比逐对运行与 pair batch=10 的实测吞吐，再按 65,000 对外推；pair batch=10 pilot 同时记录峰值 CUDA 显存。估时超过 70 小时即停止全量运行，为 72 小时作业留 2 小时余量。队列、文件系统和模型下载延迟不包含在估时内。

作业结果在 `output/vlm_hpc_10k_v8_pairbatch10_mec3/`：逐对与 pair batch=10 pilot、估时与显存、审计 CSV、有效票、计时、进度日志和 TrueSkill/Q-score 分数。VLM/TrueSkill 得分是本次固定配对图和 V8 提示词下的模型派生相对标签，不是人工评分。
