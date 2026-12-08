"""Audit the exact Qwen3 result snapshot against local original image bytes."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from extract_features import checkpoint_sha256 as sha, DEFAULT_CHECKPOINT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116'
SRC = OUT / 'sources'


def main():
    verified = {}
    for line in (SRC / 'docs/QWEN3_10K_SHA256.txt').read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        p = SRC / name
        if p.exists():
            assert sha(p) == expected, name
            verified[name] = expected
    remote = SRC / 'data/vlm_hpc_10k/manifest_10000.csv'
    local = ROOT / 'data/vlm_hpc_10k/manifest_10000.csv'
    assert sha(remote) == sha(local)
    original = pd.read_csv(remote, dtype=str)
    score = SRC / 'output/vlm_qwen3_10k_v8_pairbatch50_mec3/perception_scores.csv'
    labels = pd.read_csv(score, dtype={'image_id': str})
    assert len(labels) == 10000 and labels.image_id.is_unique
    assert not labels.isna().any().any()
    numeric = labels.select_dtypes(include='number')
    assert np.isfinite(numeric.to_numpy()).all()
    assert labels.dimension.eq('visual_pollution_v8').all()
    y = labels.visual_pollution_score_0_10
    assert y.between(0, 10).all()
    expected = 10 * (1 - (labels.trueskill_mu - labels.trueskill_mu.min()) /
                     (labels.trueskill_mu.max() - labels.trueskill_mu.min()))
    assert np.max(np.abs(y - expected)) < 2e-6
    assert labels.sort_values('rank_by_visual_pollution').visual_pollution_score_0_10.is_monotonic_decreasing
    labels['uuid'] = labels.image_id.str.removesuffix('.jpg')
    old = pd.read_csv(ROOT / 'output/vit_vp_10k_v8/image_manifest.csv', dtype={'image_id': str})
    assert len(original) == len(old) == 10000
    assert original.uuid.is_unique and old.image_id.is_unique
    assert set(original.uuid) == set(labels.uuid) == set(old.image_id)
    merged = original.merge(labels[['uuid', 'visual_pollution_score_0_10']], on='uuid', validate='one_to_one')
    merged = merged.merge(old[['image_id', 'image_path', 'city']].rename(columns={'image_id': 'uuid', 'city': 'old_city'}), on='uuid', validate='one_to_one')
    assert merged.city.eq(merged.old_city).all()
    mount = Path('/media/colin/白')
    assert mount.is_mount(), 'White disk is not mounted'
    checkpoint_hash = sha(DEFAULT_CHECKPOINT)
    assert checkpoint_hash == '9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b'
    integrity = []
    for n, row in enumerate(merged.itertuples(index=False), 1):
        path = Path(row.image_path).resolve(strict=True)
        assert path.is_relative_to(mount)
        digest = sha(path)
        assert digest == row.sha256, path
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        integrity.append({'image_id': row.uuid, 'sha256': digest, 'image_path': str(path), 'width': width, 'height': height})
        if n % 1000 == 0:
            print(f'Original image bytes and decode verified {n}/10000', flush=True)
    assert len({r['sha256'] for r in integrity}) == 10000
    pd.DataFrame(integrity).to_csv(OUT / 'image_integrity.csv', index=False)
    manifest = pd.DataFrame({'image_id': merged.uuid, 'image_path': merged.image_path,
                             'city': merged.city, 'target_visual_pollution_score_0_10': merged.visual_pollution_score_0_10})
    manifest.to_csv(OUT / 'image_manifest.csv', index=False)
    counts = manifest.groupby('city').size()
    assert len(counts) == 20 and counts.eq(500).all()
    counts.rename('n').to_csv(OUT / 'city_counts.csv')
    # Capture all old model checksums so preservation can be verified after fitting.
    old_dir = ROOT / 'output/vit_vp_10k_v8/deployment/finetuned_last2_v8'
    old_hashes = {str(p.relative_to(ROOT)): sha(p) for p in old_dir.iterdir() if p.is_file()}
    (OUT / 'old_deployment_hashes.json').write_text(json.dumps(old_hashes, indent=2))
    provenance = {'teacher': 'Qwen3-VL-8B-Instruct NF4', 'prompt': 'V8',
                  'result_commit': (OUT / 'source_commit.txt').read_text().strip(),
                  'scores': str(score), 'scores_sha256': sha(score), 'source_manifest_sha256': sha(remote),
                  'image_manifest_sha256': sha(OUT / 'image_manifest.csv'),
                  'image_integrity_sha256': sha(OUT / 'image_integrity.csv'),
                  'image_sha256_verified': 10000, 'full_image_decode_verified': 10000,
                  'join': 'stable UUID after removing .jpg suffix; one-to-one; no row-index join',
                  'direction': 'higher VP means more visually polluted; 10*(1-normalized TrueSkill mu)',
                  'label_scope': 'relative global-comparison model-derived labels, not human truth',
                  'verified_published_checksums': verified, 'large_audit_downloaded': False,
                  'source_checkpoint_sha256': checkpoint_hash}
    (OUT / 'label_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    audit = {'n': 10000, 'cities': counts.to_dict(), 'label_columns': list(labels.columns),
             'target_range': [float(y.min()), float(y.max())], 'target_mean': float(y.mean()),
             'target_std_population': float(y.std(ddof=0)), 'unmatched': 0, 'missing': 0, 'duplicate_ids': 0,
             'original_checkpoint_bytes': DEFAULT_CHECKPOINT.stat().st_size,
             'disk_free_bytes': {str(p): shutil.disk_usage(p).free for p in [ROOT, mount]},
             'existing_full_prefix_files': len(list((ROOT / 'output/vit_vp_10k_v8/prefix/edge512').glob('*.npz'))),
             'cache_decision': 'Old 10k full cache deleted; build one new edge512 cache on White disk; no existing cache altered.'}
    (OUT / 'dataset_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    from importlib.metadata import distributions
    env = '\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in distributions())) + '\n'
    (OUT / 'pip_freeze.txt').write_text(env)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
