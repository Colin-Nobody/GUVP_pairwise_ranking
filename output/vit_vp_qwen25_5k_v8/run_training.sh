#!/usr/bin/env bash
set -euo pipefail
out=output/vit_vp_qwen25_5k_v8
py=/home/colin/miniconda3/envs/guvp-vit/bin/python
"$py" -u vit_vp/train_final_10k.py --audit-dir "$out" --prefix-dir "$out/prefix" --output-dir "$out/deployment/finetuned_last2_v8" --expected-images 5000 --label-version 'V8 Qwen2.5/TrueSkill 5,000-image labels' >> "$out/training.log" 2>&1
"$py" -u vit_vp/predict_finetuned.py "$(sed -n '2p' "$out/image_manifest.csv" | cut -d, -f2)" --model-dir "$out/deployment/finetuned_last2_v8" --output "$out/smoke_prediction.csv" > "$out/smoke.log" 2>&1
