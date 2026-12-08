"""Validate final deployment and compare both teachers' ViT predictions on fixed images."""
import json
import platform
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr

from extract_features import DEFAULT_CHECKPOINT, checkpoint_sha256 as sha, require_cuda
from predict_finetuned import load_seed_model, predict_one
from score_oecd_50city_images_v8 import preprocess_cpu, score_group
from train_finetune import score_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116'
MODEL = OUT / 'deployment/finetuned_last2_qwen3_v8'
ARCHIVE = Path('/media/colin/白/GUVP_archive/oecd_europe_50city_10000')


def main():
    device = require_cuda(torch.device('cuda'))
    meta = json.loads((MODEL / 'model.json').read_text())
    assert sha(DEFAULT_CHECKPOINT) == meta['source_checkpoint_sha256']
    assert {a['seed'] for a in meta['artifacts']} == {42, 137, 2026}
    models = []
    for a in meta['artifacts']:
        assert sha(MODEL / a['weights']) == a['sha256']
        encoder, head = load_seed_model(DEFAULT_CHECKPOINT, MODEL / a['weights'], device)
        assert all(p.device.type == 'cuda' for p in encoder.parameters())
        models.append((a, encoder, head))
    train = pd.read_csv(OUT / 'image_manifest.csv')
    integrity = pd.read_csv(OUT / 'image_integrity.csv')
    train = train.merge(integrity[['image_id', 'sha256']].rename(columns={'sha256':'sha256_train'}), on='image_id', validate='one_to_one')
    train.rename(columns={'sha256':'sha256_manifest'}, inplace=True)
    train['cohort'] = 'training_overlap_10000'
    all_images = pd.read_csv(ARCHIVE / 'images_manifest_expanded_1000.csv', low_memory=False)
    external_integrity = pd.read_csv(ARCHIVE / 'image_integrity_expanded_1000.csv', dtype={'uuid': str, 'sha256': str})
    assert len(external_integrity) == 135000 and external_integrity.uuid.is_unique
    all_images = all_images.merge(external_integrity[['uuid', 'sha256', 'decode']].rename(columns={'sha256':'sha256_integrity'}), on='uuid', validate='one_to_one')
    assert all_images.decode.eq('ok').all()
    # Deterministic pre-outcome selection: first 20 alphabetic nontraining cities, first 50 UUIDs each.
    candidate = all_images.loc[~all_images.city.isin(train.city.unique())].copy()
    cities = sorted(candidate.city.unique())[:20]
    extra = candidate.loc[candidate.city.isin(cities)].sort_values(['city', 'uuid']).groupby('city').head(50).copy()
    extra = extra.rename(columns={'uuid': 'image_id', 'sha256_integrity':'sha256_train'})
    extra['image_path'] = extra.image_id.map(lambda x: str(ARCHIVE / 'images' / f'{x}.jpg'))
    extra['cohort'] = 'nontraining_cities_1000'
    assert len(extra) == 1000 and not set(extra.image_id) & set(train.image_id)
    assert not set(extra.sha256_train) & set(train.sha256_train)
    data = pd.concat([train, extra[train.columns.drop('target_visual_pollution_score_0_10')]], ignore_index=True)
    assert data.image_id.is_unique and len(data) == 11000
    data.to_csv(OUT / 'comparison_manifest.csv', index=False)
    env = {'python': platform.python_version(), 'torch': torch.__version__,
           'cuda_runtime': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
           'transformers': __import__('transformers').__version__, 'gpu': torch.cuda.get_device_name(),
           'driver': subprocess.check_output(['nvidia-smi'], text=True),
           'disk_free_bytes': {str(p): shutil.disk_usage(p).free for p in [ROOT, ARCHIVE]}}
    (OUT / 'environment.json').write_text(json.dumps(env, indent=2) + '\n')
    sample = Path(train.image_path.iloc[0])
    single = [predict_one(sample, [(e, h, a)], device, meta) for a, e, h in models]
    mean = predict_one(sample, [(e, h, a) for a, e, h in models], device, meta)
    assert np.isfinite(single).all() and abs(np.mean(single)-mean) < 1e-7
    assert abs(mean-np.mean([a['reload_smoke']['after_reload'] for a in meta['artifacts']])) < 1e-6
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    rows = []
    for offset in range(0, len(data), 64):
        groups = defaultdict(list)
        for row in data.iloc[offset:offset+64].itertuples(index=False):
            p = Path(row.image_path)
            assert sha(p) == row.sha256_train
            x, w, h = preprocess_cpu(p, 512)
            groups[(w, h)].append((row.image_id, x))
        for group in groups.values():
            for start in range(0, len(group), 8):
                batch = group[start:start+8]
                pred = score_group(torch.cat([x for _, x in batch]), models, device)
                for j, (image_id, _) in enumerate(batch):
                    vals = [float(pred[s][j]) for s in [42, 137, 2026]]
                    assert np.isfinite(vals).all()
                    rows.append({'image_id': image_id, 'qwen3_vit': float(np.mean(vals)),
                                 **{f'seed_{s}': v for s, v in zip([42, 137, 2026], vals)}})
        if offset % 512 == 0 or offset + 64 >= len(data):
            pd.DataFrame(rows).to_csv(OUT / 'qwen3_predictions_partial.csv', index=False)
            print(f'{len(rows)}/{len(data)} real images; {time.monotonic()-started:.1f}s', flush=True)
    prediction = pd.DataFrame(rows)
    assert prediction.image_id.is_unique and set(prediction.image_id) == set(data.image_id)
    old_path = ROOT / 'output/vit_vp_10k_v8/score_135city/image_predictions.csv'
    old_meta = json.loads((ROOT / 'output/vit_vp_10k_v8/deployment/finetuned_last2_v8/model.json').read_text())
    old_run = json.loads((old_path.parent / 'run_metadata.json').read_text())
    assert old_run['weights'] == {str(a['seed']): a['sha256'] for a in old_meta['artifacts']}
    assert old_run['checkpoint_sha256'] == meta['source_checkpoint_sha256']
    old = pd.read_csv(old_path).rename(columns={'predicted_vp_score': 'qwen25_vit'})
    assert old.image_id.is_unique
    merged = data.merge(prediction, on='image_id', validate='one_to_one').merge(
        old[['image_id', 'city', 'qwen25_vit']].rename(columns={'city': 'old_city'}), on='image_id', validate='one_to_one')
    assert len(merged) == 11000 and merged.city.eq(merged.old_city).all()
    merged.drop(columns='old_city', inplace=True)
    summary = {}
    for cohort, part in merged.groupby('cohort'):
        r3 = part.qwen3_vit.rank(ascending=False, method='average')
        r2 = part.qwen25_vit.rank(ascending=False, method='average')
        merged.loc[part.index, 'qwen3_rank_within_cohort'] = r3
        merged.loc[part.index, 'qwen25_rank_within_cohort'] = r2
        merged.loc[part.index, 'rank_change_qwen3_minus_qwen25'] = r3-r2
        summary[cohort] = {'n': len(part), 'cities': int(part.city.nunique()),
            'spearman': float(spearmanr(part.qwen25_vit, part.qwen3_vit).statistic),
            'pearson': float(pearsonr(part.qwen25_vit, part.qwen3_vit).statistic),
            'mae_between_predictions': float(np.mean(abs(part.qwen25_vit-part.qwen3_vit))),
            'mean_absolute_rank_change': float(np.mean(abs(r3-r2))),
            'maximum_absolute_rank_change': float(np.max(abs(r3-r2)))}
    fitted = merged.loc[merged.cohort == 'training_overlap_10000']
    summary['qwen3_training_fit_only'] = score_metrics(fitted.target_visual_pollution_score_0_10, fitted.qwen3_vit)
    summary['qwen3_training_fit_only']['n'] = 10000
    summary['qwen3_training_fit_only']['outside_0_10_count'] = int((~fitted.qwen3_vit.between(0, 10)).sum())
    old_targets = pd.read_csv(ROOT / 'output/vit_vp_10k_v8/image_manifest.csv')
    previous = fitted[['image_id', 'qwen25_vit']].merge(old_targets, on='image_id', validate='one_to_one')
    summary['qwen25_training_fit_only'] = score_metrics(previous.target_visual_pollution_score_0_10, previous.qwen25_vit)
    merged.to_csv(OUT / 'prediction_comparison.csv', index=False)
    for p, expected in json.loads((OUT / 'old_deployment_hashes.json').read_text()).items():
        assert sha(ROOT / p) == expected, p
    smoke = {'per_seed_real_image_predictions': single, 'ensemble_prediction': mean,
             'all_seed_sha256_verified': True, 'old_deployment_unchanged': True,
             'saved_and_reloaded_prediction_equal': True,
             'images_verified_and_scored': len(data), 'elapsed_seconds': time.monotonic()-started,
             'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
             'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
             'direction': 'higher means more visually polluted; outputs not clipped'}
    (OUT / 'smoke_test.json').write_text(json.dumps(smoke, indent=2) + '\n')
    summary['provenance'] = {'old_prediction_source': str(old_path), 'old_prediction_sha256': sha(old_path),
        'new_model_json_sha256': sha(MODEL / 'model.json'), 'comparison_manifest_sha256': sha(OUT / 'comparison_manifest.csv'),
        'extra_selection': 'first 20 alphabetic cities outside 20 training cities, first 50 UUIDs/city; no outcome selection',
        'scope': '10000 in-sample images plus 1000 images from 20 nontraining cities, no human or Qwen3 labels for latter',
        'limits': 'Predictor differences are not human truth errors. No new Qwen3 OOF. Fixed baseline borrowed from Qwen2.5; global teacher labels cross city folds.'}
    (OUT / 'comparison_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
