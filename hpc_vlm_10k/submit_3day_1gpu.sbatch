#!/usr/bin/env bash
#SBATCH --job-name=guvp-vlm10k-v8
#SBATCH --partition=Q10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l20:1
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=guvp-vlm10k-v8-pair10-%j.out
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
date -Is
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo "nvidia-smi not found" >&2; fi

"$python_bin" hpc_vlm_10k/prepare_dataset.py \
  --source-manifest "$source_root/images_manifest_expanded_1000.csv" \
  --source-integrity "$source_root/image_integrity_expanded_1000.csv" \
  --source-images "$source_root/images" \
  --cities-file hpc_vlm_10k/cities_20.txt \
  --output-dir data/vlm_hpc_10k \
  --seed 20261028 --replace-symlinks

"$python_bin" hpc_vlm_10k/make_pairs_10k.py \
  --manifest data/vlm_hpc_10k/manifest_10000.csv \
  --output data/vlm_hpc_10k/pairs_10000_13_per_image.csv \
  --seed 20261029

bash hpc_vlm_10k/run_vlm_10k.sh

date -Is
