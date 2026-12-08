#!/usr/bin/env python3
"""Spatial weighting, grid bootstrap, and seed sensitivity for the 135-city VP rankings."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3'
ARCHIVE = Path('/media/colin/白/GUVP_archive/oecd_europe_50city_10000')
OLD = ROOT / 'output/vit_vp_10k_v8/score_135city/image_predictions.csv'
NEW = OUT / 'image_predictions.csv'
REPS = 1000
SEED = 20261117


def grid_key(lat, lon):
    # Same approximately 1-km longitude-adjusted grid used by the existing project analyses.
    return math.floor(lat / .01), math.floor(lon * math.cos(math.radians(lat)) / .01)


def rank_desc(values):
    return pd.Series(values).rank(ascending=False, method='average').to_numpy(float)


def main():
    old = pd.read_csv(OLD, dtype={'image_id': str})
    new = pd.read_csv(NEW, dtype={'image_id': str})
    manifest = pd.read_csv(ARCHIVE / 'images_manifest_expanded_1000.csv', dtype={'uuid': str}, low_memory=False)
    integ = pd.read_csv(ARCHIVE / 'image_integrity_expanded_1000.csv', dtype={'uuid': str, 'sha256': str})
    assert len(old) == len(new) == len(manifest) == len(integ) == 135000
    assert old.image_id.is_unique and new.image_id.is_unique and manifest.uuid.is_unique and integ.uuid.is_unique
    p = old[['image_id', 'city', 'country', 'predicted_vp_score', 'seed_42_score', 'seed_137_score', 'seed_2026_score']].merge(
        new[['image_id', 'city', 'country', 'sha256', 'predicted_vp_score', 'seed_42_score', 'seed_137_score', 'seed_2026_score']],
        on='image_id', suffixes=('_qwen25', '_qwen3'), validate='one_to_one')
    assert p.city_qwen25.eq(p.city_qwen3).all() and p.country_qwen25.eq(p.country_qwen3).all()
    p = p.merge(manifest[['uuid', 'lat', 'lon']].rename(columns={'uuid': 'image_id'}), on='image_id', validate='one_to_one')
    p = p.merge(integ[['uuid', 'sha256']].rename(columns={'uuid': 'image_id', 'sha256': 'manifest_sha256'}), on='image_id', validate='one_to_one')
    assert p.sha256.eq(p.manifest_sha256).all()
    p['grid'] = [grid_key(a, b) for a, b in zip(p.lat, p.lon)]
    cities = sorted(p.city_qwen25.unique())
    assert len(cities) == 135 and p.groupby('city_qwen25').size().eq(1000).all()
    p['city'] = p.city_qwen25

    methods = {}
    grid_groups = {}
    for model in ['qwen25', 'qwen3']:
        image_col = f'predicted_vp_score_{model}'
        image_means = p.groupby('city')[image_col].mean().reindex(cities)
        cell = p.groupby(['city', 'grid'], sort=False)[image_col].mean().rename('cell_mean').reset_index()
        grid_means = cell.groupby('city').cell_mean.mean().reindex(cities)
        methods[(model, 'image_equal')] = image_means.to_numpy()
        methods[(model, 'grid_equal')] = grid_means.to_numpy()
        grid_groups[model] = {city: [g[image_col].to_numpy(float) for _, g in part.groupby('grid', sort=False)]
                              for city, part in p.groupby('city', sort=False)}

    deterministic = []
    for model in ['qwen25', 'qwen3']:
        im, gr = methods[(model, 'image_equal')], methods[(model, 'grid_equal')]
        ri, rg = rank_desc(im), rank_desc(gr)
        for i, city in enumerate(cities):
            deterministic.append({'model': model, 'city': city, 'image_weighted_mean': im[i], 'grid_weighted_mean': gr[i],
                                  'grid_minus_image_mean': gr[i]-im[i], 'image_weighted_rank': int(ri[i]),
                                  'grid_weighted_rank': int(rg[i]), 'rank_change_grid_minus_image': int(rg[i]-ri[i]),
                                  'occupied_approx_1km_cells': len(grid_groups[model][city])})
    det = pd.DataFrame(deterministic)
    det.to_csv(OUT / 'city_weighting_sensitivity.csv', index=False)

    summaries = []
    for model in ['qwen25', 'qwen3']:
        d = det.loc[det.model == model]
        summaries.append({'model': model, 'cities': len(d), 'mean_occupied_cells': float(d.occupied_approx_1km_cells.mean()),
                          'image_vs_grid_city_score_spearman': float(spearmanr(d.image_weighted_mean, d.grid_weighted_mean).statistic),
                          'image_vs_grid_city_score_pearson': float(pearsonr(d.image_weighted_mean, d.grid_weighted_mean).statistic),
                          'mean_abs_rank_change': float(d.rank_change_grid_minus_image.abs().mean()),
                          'median_abs_rank_change': float(d.rank_change_grid_minus_image.abs().median()),
                          'max_abs_rank_change': int(d.rank_change_grid_minus_image.abs().max()),
                          'mean_abs_city_score_change': float(d.grid_minus_image_mean.abs().mean())})

    rng = np.random.default_rng(SEED)
    boot_scores = {m: np.empty((REPS, len(cities)), float) for m in ['qwen25', 'qwen3']}
    cell_n = {city: len(grid_groups['qwen3'][city]) for city in cities}
    for j, city in enumerate(cities):
        # Paired spatial-cell resampling for the two models; grid means define equal-cell weighting.
        g25, g3 = grid_groups['qwen25'][city], grid_groups['qwen3'][city]
        assert len(g25) == len(g3)
        n = len(g25)
        picks = rng.integers(0, n, size=(REPS, n))
        means25 = np.array([x.mean() for x in g25]); means3 = np.array([x.mean() for x in g3])
        boot_scores['qwen25'][:, j] = means25[picks].mean(axis=1)
        boot_scores['qwen3'][:, j] = means3[picks].mean(axis=1)

    boot_rows = []
    for model in ['qwen25', 'qwen3']:
        scores = boot_scores[model]
        ranks = np.argsort(np.argsort(-scores, axis=1), axis=1) + 1
        base_ranks = rank_desc(methods[(model, 'grid_equal')]).astype(int)
        for j, city in enumerate(cities):
            city_scores = scores[:, j]
            city_ranks = ranks[:, j]
            boot_rows.append({'model': model, 'city': city, 'occupied_cells': cell_n[city],
                              'grid_equal_mean': methods[(model, 'grid_equal')][j],
                              'score_ci95_low': float(np.quantile(city_scores, .025)),
                              'score_ci95_high': float(np.quantile(city_scores, .975)),
                              'rank_point_estimate': int(base_ranks[j]),
                              'rank_ci95_low': int(np.quantile(city_ranks, .025)),
                              'rank_ci95_high': int(np.quantile(city_ranks, .975)),
                              'top10_probability': float(np.mean(city_ranks <= 10)),
                              'bottom10_probability': float(np.mean(city_ranks > 125)),
                              'rank_abs_change_median': float(np.median(np.abs(city_ranks-base_ranks[j])))})
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(OUT / 'city_spatial_bootstrap_uncertainty.csv', index=False)

    # Three fitted seeds provide a separate, very small ensemble sensitivity check.
    seed_rows = []
    for model in ['qwen25', 'qwen3']:
        seed_arrays = {}
        for seed in [42, 137, 2026]:
            col = f'seed_{seed}_score_{model}'
            seed_arrays[seed] = p.groupby('city')[col].mean().reindex(cities).to_numpy()
        ensemble = p.groupby('city')[f'predicted_vp_score_{model}'].mean().reindex(cities).to_numpy()
        ensemble_rank = rank_desc(ensemble)
        for seed, values in seed_arrays.items():
            seed_rank = rank_desc(values)
            for j, city in enumerate(cities):
                seed_rows.append({'model': model, 'seed': seed, 'city': city, 'seed_city_mean': values[j],
                                  'ensemble_city_mean': ensemble[j], 'mean_delta_seed_minus_ensemble': values[j]-ensemble[j],
                                  'seed_city_rank': int(seed_rank[j]), 'ensemble_city_rank': int(ensemble_rank[j]),
                                  'rank_delta_seed_minus_ensemble': int(seed_rank[j]-ensemble_rank[j])})
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT / 'city_seed_sensitivity.csv', index=False)
    seed_summary = []
    for (model, seed), g in seed_df.groupby(['model','seed']):
        seed_summary.append({'model':model,'seed':int(seed),'city_rank_spearman_vs_ensemble':float(spearmanr(g.seed_city_rank,g.ensemble_city_rank).statistic),
                             'mean_abs_rank_delta':float(g.rank_delta_seed_minus_ensemble.abs().mean()),
                             'max_abs_rank_delta':int(g.rank_delta_seed_minus_ensemble.abs().max()),
                             'mean_abs_city_score_delta':float(g.mean_delta_seed_minus_ensemble.abs().mean())})

    meta = {'scope':'135 European cities, 1,000 sampled images each; same image cohort for both teacher-derived ViT models.',
            'grid_definition':'floor(lat/0.01), floor(lon*cos(latitude)/0.01), matching existing project approximate 1-km grid convention.',
            'weighting':'image_equal is mean over 1,000 sampled images; grid_equal gives each occupied approximate 1-km cell equal weight regardless of images per cell.',
            'bootstrap':{'replicates':REPS,'seed':SEED,'method':'Within each city, resample occupied grid cells with replacement, keeping the number of cells fixed; recompute equal-cell mean and rank all 135 cities. Uses cell means; does not resample images within cells.','interpretation':'Conditional spatial coverage sensitivity of rankings for this fixed image archive, not human validity or a probability sample of whole-city streets.'},
            'hashes':{'qwen25_prediction_csv':hashlib.sha256(OLD.read_bytes()).hexdigest(),'qwen3_prediction_csv':hashlib.sha256(NEW.read_bytes()).hexdigest(),'image_manifest':hashlib.sha256((ARCHIVE/'images_manifest_expanded_1000.csv').read_bytes()).hexdigest(),'image_integrity_manifest':hashlib.sha256((ARCHIVE/'image_integrity_expanded_1000.csv').read_bytes()).hexdigest()},
            'image_vs_grid_summary':summaries,'seed_sensitivity_summary':seed_summary,
            'limits':['Each city has the same target sample count, but the city sample was drawn by availability and radius rules, not a probability sample of all streets.','All 10,000 training images are present in the comparison cohort for both model families; in-sample predictions are included.','Spatial bootstrap only quantifies sensitivity to resampling occupied sampled cells; it cannot recover unsampled parts of a city.','Three seeds are not independent teacher models and do not represent full training uncertainty.','Teacher score scales are model-derived and not interchangeable with human truth.']}
    (OUT / 'ranking_stability_metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({'image_vs_grid':summaries,'bootstrap_rank_interval_width_median':boot.groupby('model').apply(lambda x:float((x.rank_ci95_high-x.rank_ci95_low).median()),include_groups=False).to_dict(),'bootstrap_top10_probability_max':boot.groupby('model').top10_probability.max().to_dict(),'seed_sensitivity':seed_summary},indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
