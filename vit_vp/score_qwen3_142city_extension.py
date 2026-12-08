#!/usr/bin/env python3
"""Extend the Qwen3-supervised ViT predictions from 135k to the 142k cohort."""
import argparse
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

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=Path('/media/colin/白/GUVP_archive/mapillary_cn_us_202611')
MODEL=ROOT/'output/vit_vp_qwen3_10k_v8_20261116/deployment/finetuned_last2_qwen3_v8'
CHECKPOINT=ROOT/'models/checkpoints/dinov3_vitb.safetensors'
OLD_Q3=ROOT/'output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/image_predictions.csv'
Q25_148=ROOT/'output/vit_vp_10k_v8/score_148city_merged/image_predictions_148city.csv'
TARGET_CITIES={'Boston','Chicago','Los Angeles','New York','San Francisco','Seattle','Shanghai'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=8)
    args=p.parse_args()
    if args.limit<0 or not 1<=args.batch_size<=16: raise ValueError('Invalid limit or batch size')
    if not (ARCHIVE/'download_audit.sqlite3').is_file(): raise FileNotFoundError('CN/US image archive is not mounted')
    q25=pd.read_csv(Q25_148,dtype={'image_id':str,'mapillary_image_id':str},low_memory=False)
    q25_city_n=q25.groupby(['city','country']).image_id.transform('size')
    cohort=q25.loc[q25_city_n>=1000].copy()
    if len(cohort)!=142000 or cohort.city.nunique()!=142 or not cohort.groupby(['city','country']).size().eq(1000).all():
        raise ValueError('Qwen2.5 merged source does not contain the audited 142x1,000 cohort')
    q3=pd.read_csv(OLD_Q3,dtype={'image_id':str,'mapillary_image_id':str,'sha256':str},low_memory=False)
    if len(q3)!=135000 or q3.image_id.nunique()!=135000 or q3.city.nunique()!=135 or not q3.groupby('city').size().eq(1000).all():
        raise ValueError('Existing Qwen3 predictions are not the expected 135x1,000 cohort')
    q3_ids=set(q3.image_id); target_ids=set(cohort.image_id)
    if len(q3_ids & target_ids)!=135000 or q3_ids-target_ids:
        raise ValueError('Existing 135k Qwen3 images do not exactly match the 142k Qwen2.5 cohort subset')
    missing=cohort.loc[~cohort.image_id.isin(q3_ids)].copy()
    if len(missing)!=7000 or set(missing.city)!=TARGET_CITIES or not missing.groupby('city').size().eq(1000).all():
        raise ValueError(f'Unexpected Qwen3 extension cohort: {missing.groupby("city").size().to_dict()}')
    con=sqlite3.connect(f'file:{ARCHIVE}/download_audit.sqlite3?mode=ro',uri=True)
    aud=pd.read_sql_query("SELECT image_id,city,uuid,sha256,lat,lon,sequence_id FROM attempts WHERE status='downloaded' AND city IN ("+','.join('?'*len(TARGET_CITIES))+") ORDER BY city,sample_order",con,params=sorted(TARGET_CITIES),dtype={'image_id':str,'uuid':str,'sha256':str})
    con.close()
    aud['image_path']=[str(ARCHIVE/'images'/r.city.replace(' ','_')/(r.uuid+'.jpg')) for r in aud.itertuples()]
    if len(aud)!=7000 or aud.uuid.nunique()!=7000 or aud.sha256.nunique()!=7000 or set(aud.city)!=TARGET_CITIES or not aud.groupby('city').size().eq(1000).all():
        raise ValueError('Download audit does not provide exactly 7x1,000 unique source images')
    aud=aud.rename(columns={'image_id':'mapillary_audit_id','lat':'lat_audit','lon':'lon_audit'})
    check=missing.merge(aud,left_on=['image_id','city'],right_on=['uuid','city'],how='outer',suffixes=('_q25','_audit'),indicator=True,validate='one_to_one')
    if len(check)!=7000 or not check._merge.eq('both').all(): raise ValueError('Extension UUIDs do not map exactly to Qwen2.5 cohort')
    if not check.mapillary_image_id.eq(check.mapillary_audit_id).all() or not check.country.notna().all(): raise ValueError('Mapillary ID or country mismatch')
    if not np.allclose(check.lat,check.lat_audit,rtol=0,atol=1e-8) or not np.allclose(check.lon,check.lon_audit,rtol=0,atol=1e-8):
        raise ValueError('Coordinate mismatch between image archive and Qwen2.5 record')
    missing=check.drop(columns=['_merge']).copy()
    metadata=json.loads((MODEL/'model.json').read_text())
    if metadata.get('training_images')!=10000 or set(metadata.get('seed_ensemble',[]))!={42,137,2026} or metadata.get('feature_cache_edge')!=512:
        raise ValueError('Unexpected Qwen3 deployment model metadata')
    checkpoint_hash=checkpoint_sha256(CHECKPOINT)
    if checkpoint_hash!=metadata['source_checkpoint_sha256']: raise ValueError('Original DINOv3 checkpoint SHA-256 mismatch')
    device=require_cuda(torch.device('cuda'))
    models=[]
    weights={}
    for art in metadata['artifacts']:
        w=MODEL/art['weights']; wh=checkpoint_sha256(w)
        if wh!=art['sha256']: raise ValueError(f'Qwen3 weight SHA-256 mismatch: {w}')
        weights[str(art['seed'])]=wh
        encoder,head=load_model_seed(CHECKPOINT,w,device);models.append((art,encoder,head))
    if args.limit: missing=missing.head(args.limit).copy()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    manifest_cols=['image_id','city','country','image_path','sha256','lat','lon','sequence_id']
    missing[manifest_cols].to_csv(args.output_dir/'extension_input_manifest.csv',index=False)
    run_info={'scope':'142 cities x 1,000 images; existing 135,000 Qwen3 predictions plus GPU-scored 7,000 extension images',
       'image_count':142000 if not args.limit else len(q3)+len(missing),'extension_image_count':len(missing),'limit':args.limit,
       'extension_cities':sorted(TARGET_CITIES),'qwen25_cohort_sha256':checkpoint_sha256(Q25_148),
       'qwen3_135k_sha256':checkpoint_sha256(OLD_Q3),'extension_download_audit_sha256':checkpoint_sha256(ARCHIVE/'download_audit.sqlite3'),
       'model_json_sha256':checkpoint_sha256(MODEL/'model.json'),'weights':weights,'checkpoint_sha256':checkpoint_hash,
       'edge':512,'batch_size':args.batch_size,'model':'Qwen3 V8 10k label-supervised DINOv3 3-seed ensemble',
       'labels':'Qwen3 V8 relative pairwise-derived labels; not human truth'}
    (args.output_dir/'run_metadata.json').write_text(json.dumps(run_info,indent=2,ensure_ascii=False)+'\n')
    db=sqlite3.connect(args.output_dir/'extension_predictions.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS predictions (uuid TEXT PRIMARY KEY,image_sha256 TEXT NOT NULL,score REAL NOT NULL,seed42 REAL NOT NULL,seed137 REAL NOT NULL,seed2026 REAL NOT NULL)')
    done={r[0] for r in db.execute('SELECT uuid FROM predictions')}
    allowed=set(missing.uuid)
    if done-allowed: raise ValueError('Existing extension output contains UUIDs outside this run')
    pending=[r for r in missing.to_dict('records') if r['uuid'] not in done]
    started=time.monotonic()
    for offset in range(0,len(pending),64):
        groups=defaultdict(list)
        for row in pending[offset:offset+64]:
            path=Path(row['image_path'])
            if not path.is_file() or checkpoint_sha256(path)!=row['sha256']: raise ValueError(f'Image missing or SHA-256 mismatch: {row["uuid"]}')
            pixels,w,h=preprocess_cpu(path,512);groups[(w,h)].append((row,pixels))
        outputs=[]
        for group in groups.values():
            for start in range(0,len(group),args.batch_size):
                batch=group[start:start+args.batch_size]
                pred=score_group(torch.cat([it[1] for it in batch]),models,device)
                for j,(row,_) in enumerate(batch):
                    vals=[float(pred[s][j]) for s in (42,137,2026)]
                    if not np.isfinite(vals).all(): raise ValueError(f'Non-finite prediction: {row["uuid"]}')
                    outputs.append((row['uuid'],row['sha256'],float(np.mean(vals)),*vals))
        with db:db.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?)',outputs)
        print(f'{len(done)+min(offset+64,len(pending))}/{len(missing)} extension images; elapsed={time.monotonic()-started:.1f}s; peak_cuda_gib={torch.cuda.max_memory_allocated()/1024**3:.3f}',flush=True)
    extension=pd.read_sql_query('SELECT * FROM predictions',db)
    if len(extension)!=len(missing) or set(extension.uuid)!=set(missing.uuid): raise ValueError('Extension prediction coverage mismatch')
    if not extension.image_sha256.isin(missing.sha256).all(): raise ValueError('Extension prediction input hash mismatch')
    ext=missing.merge(extension,left_on=['uuid','sha256'],right_on=['uuid','image_sha256'],validate='one_to_one')
    if args.limit:
        print(f'GPU smoke pass: {len(extension)} Qwen3 predictions saved to {args.output_dir}',flush=True)
        return
    q3common=q3.loc[q3.image_id.isin(target_ids)].copy()
    if not q3common.image_id.is_unique or len(q3common)!=135000: raise ValueError('Qwen3 existing common-image predictions mismatch')
    ext_out=pd.DataFrame({'image_id':ext.uuid,'mapillary_image_id':ext.mapillary_audit_id,'city':ext.city,'country':ext.country,
       'oecd_region':pd.NA,'oecd_region_code':pd.NA,'lat':ext.lat_audit,'lon':ext.lon_audit,'sha256':ext.sha256,
       'predicted_vp_score':ext.score,'seed_42_score':ext.seed42,'seed_137_score':ext.seed137,'seed_2026_score':ext.seed2026,
       'model_version':'DINOv3 Qwen3 V8 10k 3-seed ensemble'})
    combined=pd.concat([q3common,ext_out],ignore_index=True)
    if combined.image_id.duplicated().any() or set(combined.image_id)!=target_ids: raise ValueError('Combined Qwen3 image IDs do not match target cohort')
    combined=cohort[['image_id','mapillary_image_id','city','country','oecd_region','oecd_region_code','lat','lon']].merge(
        combined,on='image_id',how='left',suffixes=('_target','_q3'),validate='one_to_one')
    for c in ['mapillary_image_id','city','country','oecd_region','oecd_region_code']:
        a=combined[f'{c}_target'].fillna('').astype(str); b=combined[f'{c}_q3'].fillna('').astype(str)
        if not a.eq(b).all(): raise ValueError(f'142k metadata mismatch in {c}')
        combined[c]=combined[f'{c}_target']
        combined.drop(columns=[f'{c}_target',f'{c}_q3'],inplace=True)
    for c in ['lat','lon']:
        if not np.allclose(combined[f'{c}_target'],combined[f'{c}_q3'],rtol=0,atol=1e-8): raise ValueError(f'142k coordinate mismatch in {c}')
        combined[c]=combined[f'{c}_target'];combined.drop(columns=[f'{c}_target',f'{c}_q3'],inplace=True)
    if len(combined)!=142000 or combined.image_id.nunique()!=142000 or combined.predicted_vp_score.isna().any(): raise ValueError('Final 142k output does not exactly cover target cohort')
    if not np.isfinite(combined[['predicted_vp_score','seed_42_score','seed_137_score','seed_2026_score']].to_numpy()).all(): raise ValueError('Non-finite 142k score')
    combined['sha256']=combined.image_id.map(q3.set_index('image_id').sha256).fillna(combined.image_id.map(ext.set_index('uuid').sha256))
    target=args.output_dir/'image_predictions.csv';tmp=target.with_suffix('.csv.tmp');combined.to_csv(tmp,index=False);tmp.replace(target)
    city=combined.groupby(['city','country'],as_index=False).agg(image_count=('image_id','size'),mean_vp=('predicted_vp_score','mean'),median_vp=('predicted_vp_score','median'),sd_vp=('predicted_vp_score','std'))
    city=city.sort_values(['mean_vp','city'],ascending=[False,True]).reset_index(drop=True);city.insert(0,'rank_high_vp_first',range(1,len(city)+1))
    city.to_csv(args.output_dir/'city_summary.csv',index=False)
    print(f'Complete: {len(combined)} predictions, {len(city)} cities -> {target}',flush=True)

if __name__=='__main__':main()
