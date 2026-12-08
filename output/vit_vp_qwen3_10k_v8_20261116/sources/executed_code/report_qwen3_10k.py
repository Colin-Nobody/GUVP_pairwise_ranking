"""Write a source-grounded local handoff only after successful final verification."""
import json
import shutil
from pathlib import Path

import pandas as pd

from extract_features import checkpoint_sha256 as sha, DEFAULT_CHECKPOINT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116'
MODEL = OUT / 'deployment/finetuned_last2_qwen3_v8'


def main():
    meta = json.loads((MODEL / 'model.json').read_text())
    smoke = json.loads((OUT / 'smoke_test.json').read_text())
    result = json.loads((OUT / 'comparison_summary.json').read_text())
    audit = json.loads((OUT / 'dataset_audit.json').read_text())
    epochs = pd.read_json(MODEL / 'epoch_metrics.jsonl', lines=True)
    assert len(epochs) == 24 and epochs.groupby('seed').size().eq(8).all()
    assert smoke['images_verified_and_scored'] == 11000
    for a in meta['artifacts']:
        assert sha(MODEL / a['weights']) == a['sha256']
    hashes = '\n'.join(f"{a['sha256']}  {a['weights']}" for a in meta['artifacts'])
    (MODEL / 'SHA256SUMS.txt').write_text(hashes + '\n' + f'{sha(DEFAULT_CHECKPOINT)}  {DEFAULT_CHECKPOINT}\n')
    metrics = ['| 图片集合 | N | Spearman | Pearson | 两预测 MAE | 平均绝对名次差 |', '|---|---:|---:|---:|---:|---:|']
    for k, name in [('training_overlap_10000', '全部训练图（拟合集）'), ('nontraining_cities_1000', '20个非训练城市图片（无真值标签）')]:
        r = result[k]
        metrics.append(f"| {name} | {r['n']} | {r['spearman']:.6f} | {r['pearson']:.6f} | {r['mae_between_predictions']:.6f} | {r['mean_absolute_rank_change']:.2f} |")
    table = '\n'.join(metrics)
    fit = result['qwen3_training_fit_only']
    config = json.loads((MODEL / 'fit_config.json').read_text())
    report = f'''# Qwen3 20城10k监督 ViT 本地部署报告

状态：三个 seed 均完成8轮拟合、SHA-256验证、保存前后真实图预测复现及CUDA三模型平均推理。无上传。

## 来源与数据审核

- Qwen3结果提交：`cc06b315ba75e661c760814ca45ac1f6c428c83a`（fetch后精确提取，不切换main）。输入标签 SHA-256：`350f2a98061e6d130dca10ad7e61e826917a9817fa3ea2d8a62756158023a186`，与发布清单一致。大型审计/投票LFS文件未下载。
- 10,000个稳定UUID一一连接旧20城清单，每城500图，无重复ID、缺失、非法数值或未匹配。实际标签范围0–10，均值{audit['target_mean']:.6f}。高分表示更严重视觉污染；已数值验证其为TrueSkill mu反向min-max。
- 白盘已挂载，原图逐张SHA-256与原始HPC清单一致，10,000图全解码通过，内容哈希唯一。`image_integrity.csv`记录路径、哈希及尺寸。
- 原始DINOv3 checkpoint严格架构加载，SHA-256为`{meta['source_checkpoint_sha256']}`。未使用Qwen2.5微调权重初始化。
- 本地核心训练/推理代码与历史两个部署分支一致，完整commit及逐文件哈希见`code_version_comparison.json`；执行代码快照见`sources/executed_code/`，环境见`environment_before.json`、`environment.json`、`pip_freeze.txt`。既有pip内部导入错误导致最初freeze失败，依赖清单改由importlib.metadata生成，未修改环境；原始错误与恢复说明均保留。

## 实际训练

DINOv3 ViT-B/16 LVD-1689M，冻结blocks0–9，更新零基blocks10、11及768→128→1 MLP。保持纵横比、长边512、最近16倍数、EXIF转正、RGB、Pillow bicubic、ImageNet归一化；patch mean排除CLS和4个register tokens。没有LoRA或Qwen文本输入，没有混合教师标签。

沿用Qwen2.5的可比基线：backbone LR1e-5、head LR1e-4、AdamW weight decay0.01、dropout0.5、5轮warmup后cosine、每seed8轮、seed42/137/2026；同尺寸微批4、梯度累积目标16（沿用原代码按图像数累积规则，边界批可能略超16），训练集内目标标准化及MSE。三seed预测反标准化后算术平均，不截断分数。没有为适配显存改变batch或梯度流程。

新入口从旧训练脚本派生，仅适配Qwen3来源与元数据、加入每轮在线训练MSE/耗时和有限值检查、增加16图GPU前后向/保存重载pilot。训练输入逐值与Qwen3原表校验，manifest SHA-256为`{config['manifest_sha256']}`。

旧10k缓存只剩索引，完整NPZ已在历史清理中删除；旧2图pilot缺少完整兼容来源记录。本次仅在白盘生成一份edge512缓存（约12.07 GiB），项目prefix是符号链接，未复制第二份、未修改或删除旧缓存。缓存来源、冻结层、dtype、变换代码哈希、ID顺序记录在`prefix/provenance.json`。它可供后续相同图像和变换的标签实验复用；日常推理无需缓存。

24轮训练合计{epochs.elapsed_seconds.sum():.1f}秒（不含审计、缓存、加载、最终推理），每轮约{epochs.elapsed_seconds.min():.1f}–{epochs.elapsed_seconds.max():.1f}秒。训练记录峰值CUDA allocated {epochs.peak_cuda_allocated_bytes.max()/1024**3:.3f} GiB。逐轮日志见`deployment/finetuned_last2_qwen3_v8/epoch_metrics.jsonl`和`training.log`。

## 验证与解释边界

没有新增Qwen3 OOF。旧Qwen2.5外折可从已有OOF精确恢复（`recovered_qwen25_outer_test_cities.csv`），但未找到10k精确内折文件；旧360次内层搜索累计49.09小时，尚不含外折重训。此次优先完成部署拟合，未重跑嵌套搜索；512/1e-5/8是借用配置，不是已证实的Qwen3最优配置。历史Qwen2.5 OOF参考另存于`qwen25_reference/`，不与Qwen3训练拟合并列为泛化评估。

Qwen3三seed集成对自身10k标签的训练内拟合：MAE {fit['mae']:.6f}、Spearman {fit['spearman']:.6f}、Pearson {fit['pearson']:.6f}，超出0–10的预测{fit['outside_0_10_count']}张。**这不是未见城市或外部准确率。**

以下是在相同图片上对比新Qwen3 ViT与旧Qwen2.5 ViT（旧预测模型哈希与原部署权重一致），使用相同原图全模型前向及预处理。非训练城市集按固定规则取训练20城外按字母顺序前20城、每城UUID排序前50图，1,000图与训练图ID和内容哈希均不重叠；这些图片已有旧模型历史预测，且没有独立人工/Qwen3真值，因此仅为描述性模型比较。

{table}

逐图seed输出、排名和名次差见`prediction_comparison.csv`；清单见`comparison_manifest.csv`，完整统计与来源哈希见`comparison_summary.json`。两模型标签尺度均源于各自比较图，预测差异和MAE不能解释成人类真值误差。全局成对比较生成标签包含跨城信息，即使后续运行城市OOF，也不能自动隔离教师标签生成阶段的信息交叉。

最终真实图GPU推理覆盖11,000张，三seed全部有限且均值正确，峰值CUDA allocated {smoke['peak_cuda_allocated_bytes']/1024**3:.3f} GiB。每seed保存前后同图预测一致，详情见`model.json`的`reload_smoke`、`pilot.json`与`smoke_test.json`。旧10k部署目录所有文件哈希与训练前一致。

## 部署文件与用法

模型目录：`{MODEL}`。

```text
{hashes}
```

每份safetensors仅包含末两层和回归头，**必须同时保留原始DINOv3 checkpoint**，不是完整独立编码器。`model.json`、`fit_config.json`、`SHA256SUMS.txt`及三个seed权重共同交付；标签、图像来源、环境与训练日志在上级实验目录。

在项目根目录执行（输入可为单图或目录）：

```bash
/home/colin/miniconda3/envs/guvp-vit/bin/python vit_vp/predict_finetuned.py /path/to/image_or_directory \\
  --model-dir output/vit_vp_qwen3_10k_v8_20261116/deployment/finetuned_last2_qwen3_v8 \\
  --checkpoint models/checkpoints/dinov3_vitb.safetensors \\
  --output output/vit_vp_qwen3_10k_v8_20261116/new_predictions.csv
```

务必显式指定新model-dir，默认仍是旧模型。推理需要CUDA；输出越高表示模型预测的视觉污染越严重。
'''
    (OUT / 'REPORT.md').write_text(report)
    for name in ['verify_qwen3_10k.py', 'report_qwen3_10k.py', 'score_oecd_50city_images_v8.py']:
        shutil.copy2(ROOT / 'vit_vp' / name, OUT / 'sources/executed_code' / name)
    paths = [p for p in OUT.rglob('*') if p.is_file() and 'prefix' not in p.relative_to(OUT).parts
             and p.name not in ['OUTPUT_SHA256.txt', 'COMPLETE'] and p.suffix not in ['.log']]
    (OUT / 'OUTPUT_SHA256.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in sorted(paths)))
    (OUT / 'COMPLETE').write_text('All three seeds trained, reloaded and validated; 11000-image comparison complete. No new Qwen3 OOF.\n')
    print(str(OUT / 'REPORT.md'))


if __name__ == '__main__':
    main()
