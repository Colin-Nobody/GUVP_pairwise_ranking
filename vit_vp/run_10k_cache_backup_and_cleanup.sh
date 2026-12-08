#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pilot_pid="${1:?provide the pilot process PID}"
while kill -0 "$pilot_pid" 2>/dev/null; do sleep 15; done
python -c 'import json; s=json.load(open("output/vit_vp_10k_v8/cache_backup_lfs/state.json")); assert len(s["shards"]) == 1, "Pilot failed or did not commit verified shard"'
export PATH="/tmp/guvp-lfs-tool/usr/bin:$PATH"
export GIT_TERMINAL_PROMPT=0
python -u vit_vp/backup_10k_prefix_lfs.py
python -u vit_vp/cleanup_verified_10k_prefix.py
