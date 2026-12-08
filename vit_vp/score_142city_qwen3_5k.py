#!/usr/bin/env python3
"""Score all 142,000 images with a selected independently fitted 5k ViT ensemble."""
import argparse
import fcntl
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extract_features import checkpoint_sha256, require_cuda
from score_oecd_50city_images_v8 import load_model_seed, preprocess_cpu, score_group

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/colin/白1/GUVP_archive')
EXPERIMENT = ROOT / 'output/vit_vp_qwen3_5k_v8'
CHECKPOINT = ROOT / 'models/checkpoints/dinov3_vitb.safetensors'
COHORT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116/score_142city_qwen3/image_predictions.csv'
REFERENCE = ROOT / 'output/vit_vp_10k_v8/score_148city_merged/image_predictions_148city.csv'
COLUMNS = ['image_id', 'mapillary_image_id', 'city', 'country', 'oecd_region',
           'oecd_region_code', 'lat', 'lon', 'sha256']
EXTENSION = {'Boston', 'Chicago', 'Los Angeles', 'New York', 'San Francisco', 'Seattle', 'Shanghai'}
VERSION = 'DINOv3 Qwen3 V8 5k 3-seed ensemble'


def load_cohort(experiment):
    if not ARCHIVE.parent.is_mount():
        raise RuntimeError(f'Image archive drive is not mounted at {ARCHIVE.parent}')
    dtype = {'image_id': str, 'mapillary_image_id': str, 'oecd_region_code': str}
    manifest = pd.read_csv(COHORT, usecols=COLUMNS, dtype=dtype)
    reference = pd.read_csv(REFERENCE, usecols=['image_id', 'mapillary_image_id', 'city'], dtype=dtype)
    counts = reference.groupby('city').city.transform('size')
    reference = reference.loc[counts.eq(1000)]
    keys = ['image_id', 'mapillary_image_id', 'city']
    if (len(manifest) != 142000 or manifest.city.nunique() != 142
            or not manifest.groupby('city').size().eq(1000).all()
            or not manifest.image_id.is_unique or not manifest.mapillary_image_id.is_unique
            or not manifest.sha256.is_unique or not manifest.sha256.str.fullmatch('[0-9a-f]{64}').all()
            or not manifest[keys].equals(reference[keys].reset_index(drop=True))):
        raise ValueError('The archived manifest must match the frozen 142-city cohort')
    train_ids = pd.read_csv(experiment / 'image_manifest.csv', usecols=['image_id']).image_id
    manifest['training_image'] = manifest.image_id.isin(train_ids)
    if len(train_ids) != 5000 or manifest.training_image.sum() != 5000:
        raise ValueError('Expected exactly 5,000 training images in the 142-city cohort')
    manifest['image_path'] = [
        str((ARCHIVE / 'mapillary_cn_us_202611/images' / row.city.replace(' ', '_')
             if row.city in EXTENSION else ARCHIVE / 'oecd_europe_50city_10000/images')
            / f'{row.image_id}.jpg')
        for row in manifest.itertuples(index=False)
    ]
    return manifest



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--teacher', choices=('qwen3', 'gemma-e4b', 'qwen25'), default='qwen3')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()
    if not 1 <= args.batch_size <= 16 or args.limit < 0:
        raise ValueError('Invalid batch size or limit')
    experiment = EXPERIMENT
    teacher = 'Qwen3-VL-8B-Instruct'
    version = VERSION
    if args.teacher == 'gemma-e4b':
        experiment = ROOT / 'output/vit_vp_gemma_e4b_5k_v8'
        teacher = 'google/gemma-4-E4B-it-qat-q4_0-gguf'
        version = 'DINOv3 Gemma E4B V8 5k 3-seed ensemble'
    elif args.teacher == 'qwen25':
        experiment = ROOT / 'output/vit_vp_qwen25_5k_v8'
        teacher = 'Qwen/Qwen2.5-VL-7B-Instruct'
        version = 'DINOv3 Qwen2.5 V8 5k 3-seed ensemble'
    model = experiment / 'deployment/finetuned_last2_v8'
    manifest = load_cohort(experiment)
    if args.limit:
        manifest = manifest.head(args.limit).copy()
    metadata = json.loads((model / 'model.json').read_text())
    if metadata['training_images'] != 5000 or metadata['label_provenance']['teacher'] != teacher or set(metadata['seed_ensemble']) != {42, 137, 2026} or metadata['feature_cache_edge'] != 512:
        raise ValueError('Unexpected model metadata')
    if checkpoint_sha256(CHECKPOINT) != metadata['source_checkpoint_sha256']:
        raise ValueError('Base checkpoint hash mismatch')
    device = require_cuda(torch.device('cuda'))
    models = []
    for artifact in metadata['artifacts']:
        weight = model / artifact['weights']
        if checkpoint_sha256(weight) != artifact['sha256']:
            raise ValueError(f'Weight hash mismatch: {weight}')
        encoder, head = load_model_seed(CHECKPOINT, weight, device)
        models.append((artifact, encoder, head))
    weights = {str(a['seed']): a['sha256'] for a in metadata['artifacts']}
    run_info = {
        'cohort_sha256': checkpoint_sha256(COHORT),
        'reference_sha256': checkpoint_sha256(REFERENCE),
        'training_manifest_sha256': checkpoint_sha256(experiment / 'image_manifest.csv'),
        'model_json_sha256': checkpoint_sha256(model / 'model.json'),
        'image_count': len(manifest), 'limit': args.limit,
        'model': version, 'weights': weights, 'archive': str(ARCHIVE),
        'checkpoint_sha256': metadata['source_checkpoint_sha256'],
        'edge': 512, 'batch_size': args.batch_size,
        'training_overlap': int(manifest.training_image.sum()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.output_dir / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    info_path = args.output_dir / 'run_metadata.json'
    if info_path.exists():
        if json.loads(info_path.read_text()) != run_info:
            raise ValueError('Existing run metadata differs; refusing to mix outputs')
    elif (args.output_dir / 'predictions.sqlite3').exists():
        raise ValueError('Existing prediction database is missing run metadata')
    else:
        temp = info_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(run_info, indent=2) + '\n')
        temp.replace(info_path)
    print(f'{version}: {len(manifest):,} images; CUDA device {torch.cuda.get_device_name(device)}', flush=True)
    db = sqlite3.connect(args.output_dir / 'predictions.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS predictions (idx INTEGER PRIMARY KEY, image_id TEXT UNIQUE NOT NULL, score REAL NOT NULL, seed42 REAL NOT NULL, seed137 REAL NOT NULL, seed2026 REAL NOT NULL)')
    done = {row[0] for row in db.execute('SELECT idx FROM predictions')}
    if done - set(range(len(manifest))):
        raise ValueError('Existing predictions outside manifest range')
    records = manifest.to_dict('records')
    pending = [(i, row) for i, row in enumerate(records) if i not in done]
    started = time.monotonic()
    for offset in range(0, len(pending), 64):
        groups = defaultdict(list)
        for idx, row in pending[offset:offset+64]:
            path = Path(row['image_path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f"Original image hash mismatch: {row['image_id']}")
            pixels, width, height = preprocess_cpu(path, 512)
            groups[(width, height)].append((idx, row, pixels))
        batch_results = []
        for group in groups.values():
            for start in range(0, len(group), args.batch_size):
                batch = group[start:start+args.batch_size]
                pred = score_group(torch.cat([entry[2] for entry in batch]), models, device)
                for j, (idx, row, _) in enumerate(batch):
                    vals = [float(pred[s][j]) for s in (42, 137, 2026)]
                    if not all(np.isfinite(vals)):
                        raise ValueError(f"Nonfinite prediction: {row['image_id']}")
                    batch_results.append((idx, row['image_id'], float(np.mean(vals)), *vals))
        with db:
            db.executemany('INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)', batch_results)
        completed = len(done) + min(offset + 64, len(pending))
        print(f'{completed}/{len(manifest)} images; elapsed={time.monotonic()-started:.1f}s; peak_cuda_gib={torch.cuda.max_memory_allocated()/1024**3:.3f}', flush=True)
    predictions = pd.read_sql_query('SELECT * FROM predictions ORDER BY idx', db)
    if len(predictions) != len(manifest) or predictions.image_id.tolist() != manifest.image_id.tolist():
        raise ValueError('Prediction coverage/order mismatch')
    result = manifest[COLUMNS + ['training_image']].copy()
    result['predicted_vp_score'] = predictions.score
    for seed in (42, 137, 2026):
        result[f'seed_{seed}_score'] = predictions[f'seed{seed}']
    result['model_version'] = version
    target = args.output_dir / 'image_predictions.csv'
    temp = target.with_suffix('.csv.tmp')
    result.to_csv(temp, index=False)
    temp.replace(target)
    summary = result.groupby(['city', 'country'], as_index=False).agg(image_count=('image_id', 'size'), mean_vp=('predicted_vp_score', 'mean'), median_vp=('predicted_vp_score', 'median'), sd_vp=('predicted_vp_score', 'std'))
    summary = summary.sort_values(['mean_vp', 'city'], ascending=[False, True])
    summary.insert(0, 'rank_high_vp_first', range(1, len(summary) + 1))
    target_summary = args.output_dir / 'city_summary.csv'
    temp_summary = target_summary.with_suffix('.csv.tmp')
    summary.to_csv(temp_summary, index=False)
    temp_summary.replace(target_summary)
    print(f'Complete: {len(result)} images -> {target}', flush=True)


if __name__ == '__main__':
    main()
