#!/usr/bin/env bash
#SBATCH --job-name=qwen3-global25
#SBATCH --partition=Q10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l20:1
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=qwen3-global25-%j.out
#SBATCH --export=ALL

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
mkdir -p output
exec 9>output/qwen3_global_25k.lock
flock -n 9 || { echo "Experiment already running"; exit 1; }
source jobs/lib/q10_python.sh
q10_load_config "$PWD"
q10_resolve_python
test -s hpc_vlm_10k/vlm_qwen3_local.py
if [[ ! -d output/qwen3_global_25k ]]; then
  "$PYTHON_BIN" global25/prepare.py
fi

"$PYTHON_BIN" -u global25/run.py &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
while true; do
  set +e
  wait "$child"
  rc=$?
  set -e
  if kill -0 "$child" 2>/dev/null; then
    continue
  fi
  exit "$rc"
done
