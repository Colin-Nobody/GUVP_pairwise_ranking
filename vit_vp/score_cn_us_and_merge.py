#!/usr/bin/env python3
"""Score verified CN/US images with the 10k ensemble and merge with 135 cities."""
import csv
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
from survey_mapillary_cn_us import CITIES

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/vit_vp_10k_v8/score_135city'
MODEL=ROOT/'output/vit_vp_10k_v8/deployment/finetuned_last2_v8'
CHECKPOINT=ROOT/'models/checkpoints/dinov3_vitb.safetensors'
ARCHIVE=Path('/media/colin/白/GUVP_archive/mapillary_cn_us_202611')
OUT=ROOT/'output/vit_vp_10k_v8/score_148city_merged'
EXPECTED={'Shanghai':1000,'New York':1000,'Los Angeles':1000,'Chicago':1000,'San Francisco':1000,'Boston':1000,'Seattle':1000,'Guangzhou':185,'Shenzhen':413,'Chengdu':118,'Wuhan':145,'Hangzhou':86,'Nanjing':99}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(f'file:{ARCHIVE}/download_audit.sqlite3?mode=ro',uri=True) as conn:
        data=pd.read_sql_query("SELECT image_id,city,uuid,sha256,lat,lon,sequence_id FROM attempts WHERE status='downloaded' ORDER BY city,sample_order",conn,dtype={'image_id':str,'uuid':str})
    if len(data)!=8046 or data.uuid.nunique()!=8046 or data.sha256.nunique()!=8046 or data.groupby('city').size().to_dict()!=EXPECTED:
        raise ValueError('CN/US download audit does not match the validated sample')
    data['image_path']=[str(ARCHIVE/'images'/r.city.replace(' ','_')/(r.uuid+'.jpg')) for r in data.itertuples()]
    baseline_info=json.loads((BASE/'run_metadata.json').read_text())
    meta=json.loads((MODEL/'model.json').read_text())
    meta_hash=checkpoint_sha256(MODEL/'model.json')
    if meta_hash!=baseline_info['model_json_sha256'] or meta['training_images']!=10000 or set(meta['seed_ensemble'])!={42,137,2026}:
        raise ValueError('New predictions must use exactly the same 10k model as the 135-city results')
    if checkpoint_sha256(CHECKPOINT)!=meta['source_checkpoint_sha256']:
        raise ValueError('Base checkpoint mismatch')
    device=require_cuda(torch.device('cuda'))
    models=[]
    for art in meta['artifacts']:
        weight=MODEL/art['weights']
        if checkpoint_sha256(weight)!=art['sha256'] or art['sha256']!=baseline_info['weights'][str(art['seed'])]: raise ValueError('Seed weight mismatch')
        encoder,head=load_model_seed(CHECKPOINT,weight,device); models.append((art,encoder,head))
    audit_hash=checkpoint_sha256(ARCHIVE/'download_audit.sqlite3')
    run_info={'model_json_sha256':meta_hash,'weights':baseline_info['weights'],'checkpoint_sha256':meta['source_checkpoint_sha256'],
              'new_image_count':len(data),'new_audit_sha256':audit_hash,'baseline_image_predictions_sha256':checkpoint_sha256(BASE/'image_predictions.csv'),
              'image_counts':EXPECTED,'model':'10k V8 three-seed ensemble; fixed original scale',
              'limitation':'6 new Chinese cities have fewer than 1000 images; new regions are outside the European training geography and not human-validated.'}
    info_path=OUT/'run_metadata.json'
    if info_path.exists() and json.loads(info_path.read_text())!=run_info: raise ValueError('Existing results use a different dataset or model')
    info_path.write_text(json.dumps(run_info,indent=2,ensure_ascii=False)+'\n')
    db=sqlite3.connect(OUT/'new_predictions.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS predictions (uuid TEXT PRIMARY KEY, image_sha256 TEXT NOT NULL, score REAL NOT NULL, seed42 REAL NOT NULL, seed137 REAL NOT NULL, seed2026 REAL NOT NULL)')
    done={r[0] for r in db.execute('SELECT uuid FROM predictions')}
    if done-set(data.uuid): raise ValueError('Existing predictions contain unknown images')
    records=data.to_dict('records'); pending=[r for r in records if r['uuid'] not in done]; started=time.monotonic()
    for offset in range(0,len(pending),64):
        groups=defaultdict(list)
        for row in pending[offset:offset+64]:
            path=Path(row['image_path'])
            if checkpoint_sha256(path)!=row['sha256']: raise ValueError(f'Image hash mismatch: {row["uuid"]}')
            tensor,w,h=preprocess_cpu(path,512); groups[(w,h)].append((row,tensor))
        results=[]
        for group in groups.values():
            for start in range(0,len(group),8):
                batch=group[start:start+8]; pred=score_group(torch.cat([x[1] for x in batch]),models,device)
                for i,(row,_) in enumerate(batch):
                    vals=[float(pred[s][i]) for s in (42,137,2026)]
                    if not np.isfinite(vals).all(): raise ValueError('Nonfinite prediction')
                    results.append((row['uuid'],row['sha256'],float(np.mean(vals)),*vals))
        with db: db.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?)',results)
        n=len(done)+min(offset+64,len(pending)); print(f'{n}/{len(data)} images scored; elapsed={time.monotonic()-started:.1f}s; peak_cuda_gib={torch.cuda.max_memory_allocated()/1024**3:.3f}',flush=True)
    predictions=pd.read_sql_query('SELECT * FROM predictions',db)
    data=data.merge(predictions,on='uuid',validate='one_to_one')
    if len(data)!=8046 or not data.sha256.eq(data.image_sha256).all(): raise ValueError('Prediction coverage or hashes do not match')
    data['country']=data.city.map({x[0]:x[1] for x in CITIES})
    if data.country.isna().any(): raise ValueError('Unknown city')
    new=pd.DataFrame({'image_id':data.uuid,'mapillary_image_id':data.image_id,'city':data.city,'country':data.country,
        'oecd_region':pd.NA,'oecd_region_code':pd.NA,'lat':data.lat,'lon':data.lon,'predicted_vp_score':data.score,
        'seed_42_score':data.seed42,'seed_137_score':data.seed137,'seed_2026_score':data.seed2026,
        'model_version':'DINOv3 V8 10k 3-seed ensemble','cohort':'new_cn_us','training_image':False})
    old=pd.read_csv(BASE/'image_predictions.csv',dtype={'image_id':str,'mapillary_image_id':str,'oecd_region_code':str},low_memory=False)
    if len(old)!=135000 or old.image_id.nunique()!=135000 or set(old.city).intersection(set(new.city)) or set(old.image_id).intersection(set(new.image_id)):
        raise ValueError('Baseline and new images/cities overlap or baseline coverage changed')
    train=pd.read_csv(ROOT/'data/vlm_hpc_10k/manifest_10000.csv',usecols=['uuid'],dtype=str)
    if len(train)!=10000 or not set(train.uuid).issubset(set(old.image_id)): raise ValueError('Training overlap mismatch')
    old['cohort']='europe_135'; old['training_image']=old.image_id.isin(set(train.uuid))
    combined=pd.concat([old,new],ignore_index=True)
    if len(combined)!=143046 or combined.image_id.nunique()!=len(combined) or combined.city.nunique()!=148: raise ValueError('Merged coverage mismatch')
    if not np.isfinite(combined[['predicted_vp_score','seed_42_score','seed_137_score','seed_2026_score']].to_numpy(dtype=float)).all(): raise ValueError('Nonfinite merged scores')
    for frame,path in [(new,OUT/'new_cn_us_image_predictions.csv'),(combined,OUT/'image_predictions_148city.csv')]:
        tmp=path.with_suffix('.csv.tmp'); frame.to_csv(tmp,index=False); tmp.replace(path)
    city=combined.groupby(['city','country','cohort'],as_index=False).agg(image_count=('image_id','size'),mean_vp=('predicted_vp_score','mean'),median_vp=('predicted_vp_score','median'),sd_vp=('predicted_vp_score','std'),training_images=('training_image','sum'))
    city=city.sort_values(['mean_vp','city'],ascending=[False,True]).reset_index(drop=True); city.insert(0,'rank',range(1,len(city)+1)); city['under_1000_images']=city.image_count<1000
    city.to_csv(OUT/'city_rankings_148.csv',index=False)
    print(f'Complete: {len(new)} new images; {len(combined)} images, {len(city)} cities -> {OUT}',flush=True)

if __name__=='__main__': main()
