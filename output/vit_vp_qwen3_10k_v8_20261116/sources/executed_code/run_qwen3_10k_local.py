"""Run the isolated cache and deploy fit after the independent image audit finishes."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116'
sys.path.insert(0, str(ROOT / 'vit_vp'))
from extract_features import checkpoint_sha256 as sha


def main():
    os.chdir(ROOT)
    audit_pid = int(sys.argv[1])
    while not (OUT / 'pip_freeze.txt').exists():
        try:
            os.kill(audit_pid, 0)
        except ProcessLookupError:
            raise RuntimeError('Image audit exited without all required outputs; inspect audit.log')
        time.sleep(5)
    provenance = json.loads((OUT / 'label_provenance.json').read_text())
    assert provenance['image_sha256_verified'] == provenance['full_image_decode_verified'] == 10000
    white = Path('/media/colin/白')
    assert white.is_mount()
    cache = white / 'GUVP_storage/vit_prefix_qwen3_10k_edge512_20261116'
    # Prior measured cache was 12,957,765,632 bytes; preserve >= 4 GiB free.
    assert shutil.disk_usage(white).free > 12957765632 + 4 * 1024**3
    assert shutil.disk_usage(ROOT).free > 3 * 1024**3
    cache.mkdir(exist_ok=False)
    (OUT / 'prefix').symlink_to(cache, target_is_directory=True)
    for name in ['train_qwen3_10k.py', 'run_qwen3_10k_local.py', 'prepare_qwen3_10k.py',
                 'train_finetune.py', 'extract_features.py', 'predict_finetuned.py', 'cache_frozen_prefix.py']:
        target = OUT / 'sources/executed_code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'vit_vp' / name, target)
    with (OUT / 'cache.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'vit_vp/cache_frozen_prefix.py',
                        '--audit-dir', str(OUT), '--output-dir', str(cache), '--edges', '512'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    cache_provenance = {'source_checkpoint_sha256': provenance['source_checkpoint_sha256'],
                        'image_manifest_sha256': sha(OUT / 'image_manifest.csv'),
                        'image_integrity_sha256': sha(OUT / 'image_integrity.csv'),
                        'id_order': 'index.csv image_id matches image_manifest.csv exactly',
                        'index_sha256': sha(cache / 'edge512/index.csv'),
                        'original_metadata_sha256': sha(cache / 'metadata.json'),
                        'frozen_blocks_zero_based': list(range(10)),
                        'edge': 512, 'generation_autocast': 'bfloat16 CUDA', 'stored_dtype': 'float16',
                        'preprocess': 'extract_features.preprocess; unchanged from Qwen2.5 10k',
                        'code_sha256': {n: sha(ROOT / 'vit_vp' / n) for n in
                                       ['cache_frozen_prefix.py', 'extract_features.py', 'train_finetune.py']}}
    import pandas as pd
    assert pd.read_csv(cache / 'edge512/index.csv').image_id.tolist() == pd.read_csv(OUT / 'image_manifest.csv').image_id.tolist()
    assert len(list((cache / 'edge512').glob('*.npz'))) == 10000
    (cache / 'provenance.json').write_text(json.dumps(cache_provenance, indent=2) + '\n')
    with (OUT / 'training.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'vit_vp/train_qwen3_10k.py'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    (OUT / 'TRAINING_COMPLETE').write_text('All three seeds saved; final comparison and smoke verification still required.\n')
    print('All three seeds trained. Run verify_qwen3_10k.py next.', flush=True)


if __name__ == '__main__':
    main()
