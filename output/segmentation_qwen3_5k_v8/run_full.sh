#!/usr/bin/env bash
set -euo pipefail

out=output/segmentation_qwen3_5k_v8
py="$HOME/miniconda3/envs/guvp-seg/bin/python"
project="$PWD/segmentation/mapillary_vistas"
config="$project/configs/deeplabv3plus_r50-d8_1xb2-450k-mapillary-v2-baseline-resize.py"
original=$(readlink output/deeplabv3plus_r50_mapillary_v2_baseline_resize_b1_450k/best_mIoU_iter_772000.pth)
checkpoint="/media/colin/白1/${original#/media/colin/白/}"
export PYTHONPATH="$project:$PWD/segmentation/vendor/mmsegmentation"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

test -f "$checkpoint"
test ! -f "$out/regression/REPORT.md"
if [[ ! -f "$out/run_config.json" || ! -f "$out/baseline/semantic_features_raw.csv" ]]; then
    "$py" -u segmentation/run_audit.py --manifest "$out/segmentation_manifest.csv" \
        --output-dir "$out" --mode baseline --device cuda:0 --config "$config" \
        --checkpoint "$checkpoint" --expected-images 5000
fi
"$py" -u segmentation/build_elastic_net_dataset.py --manifest "$out/segmentation_manifest.csv" \
    --semantic-features "$out/baseline/semantic_features_raw.csv" --run-config "$out/run_config.json" \
    --output-dir "$out" --inference-mode 'single-scale whole-image aspect-ratio-preserving baseline'
"$py" -u scripts/fit_vp_pollution_elastic_net.py --run-dir "$out" --output-dir "$out/regression" \
    --target visual_pollution_score_0_10 --outer-repeats 10 --bootstrap 250
