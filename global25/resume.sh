#!/usr/bin/env bash
# Submit from the GUVP repository root after the previous job has stopped.
set -euo pipefail
test -s output/qwen3_global_25k/pairs.csv
sbatch global25/job.sbatch
