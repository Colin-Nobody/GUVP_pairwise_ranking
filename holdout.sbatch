#!/usr/bin/env bash
#SBATCH --job-name=qwen3-holdout
#SBATCH --partition=Q10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l20:1
#SBATCH --mem=32G
#SBATCH --time=5-00:00:00
#SBATCH --output=qwen3-holdout-%j.out
#SBATCH --export=ALL

set -euo pipefail
project_root="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-/share/home/sgxcw3/GUVP_pairwise_ranking}}"
source_root="$project_root/oecd_europe_50city_10000"
cd "$project_root"

source "$project_root/jobs/lib/q10_python.sh"
q10_load_config "$project_root"
q10_resolve_python
python_bin="$PYTHON_BIN"
export PROJECT_ROOT="$project_root"

echo "Job: ${SLURM_JOB_ID:-unknown}"
echo "Host: $(hostname)"
data_root="$project_root/output/qwen3_vit_unseen_20city_5k"
model_dir="$project_root/output/vit_vp_qwen3_5k_v8/deployment/finetuned_last2_v8"
if [[ ! -s "$data_root/vit_predictions.csv" ]]; then
  "$python_bin" vit_vp/predict_finetuned.py "$data_root/images" \
    --model-dir "$model_dir" --checkpoint models/checkpoints/dinov3_vitb.safetensors \
    --output "$data_root/vit_predictions.tmp.csv"
  mv "$data_root/vit_predictions.tmp.csv" "$data_root/vit_predictions.csv"
fi
bash holdout_vlm.sh
"$python_bin" holdout.py --evaluate
