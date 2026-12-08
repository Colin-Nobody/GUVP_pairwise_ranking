#!/usr/bin/env python3
"""Score the audited Tokyo 1,000-image sample with the existing 10k ensemble."""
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
ARCHIVE=Path('/media/colin/白/GUVP_archive/mapillary_tokyo_202611')
MODEL=ROOT/'output/vit_vp_10k_v8/deployment/finetuned_last2_v8'
BASE=ROOT/'output/vit_vp_10k_v8/score_148city_merged'
CKPT=ROOT/'models/checkpoints/dinov3_vitb.safetensors'
OUT=ROOT/'output/vit_vp_10k_v8/score_tokyo_1000'

def main():
    with sqlite3.connect(f'file:{ARCHIVE}/download_audit.sqlite3?mode=ro',uri=True) as db:
        images=pd.read_sql_query("SELECT image_id,uuid,sha256,lat,lon,sequence_id,sample_order FROM attempts WHERE city='Tokyo' AND status='downloaded' ORDER BY sample_order",db,dtype={'image_id':str,'uuid':str})
    if len(images)!=1000 or any(images[x].nunique()!=1000 for x in ('image_id','uuid','sha256','sequence_id')):
        raise ValueError('Expected 1000 unique audited Tokyo images')
    meta=json.loads((MODEL/'model.json').read_text()); base_meta=json.loads((BASE/'run_metadata.json').read_text())
    if checkpoint_sha256(MODEL/'model.json')!=base_meta['model_json_sha256'] or checkpoint_sha256(CKPT)!=meta['source_checkpoint_sha256']:
        raise ValueError('Model differs from the 148-city scoring model')
    device=require_cuda(torch.device('cuda')); models=[]
    for artifact in meta['artifacts']:
        path=MODEL/artifact['weights']
        if checkpoint_sha256(path)!=artifact['sha256'] or artifact['sha256']!=base_meta['weights'][str(artifact['seed'])]: raise ValueError('Seed hash mismatch')
        enc,head=load_model_seed(CKPT,path,device); models.append((artifact,enc,head))
    if {x[0]['seed'] for x in models}!={42,137,2026}: raise ValueError('Unexpected ensemble')
    OUT.mkdir(parents=True,exist_ok=True); results=[]; started=time.monotonic()
    for offset in range(0,len(images),64):
        groups=defaultdict(list)
        for row in images.iloc[offset:offset+64].itertuples(index=False):
            path=ARCHIVE/'images/Tokyo'/(row.uuid+'.jpg')
            if checkpoint_sha256(path)!=row.sha256: raise ValueError(f'Image checksum mismatch: {row.uuid}')
            pixel,w,h=preprocess_cpu(path,512); groups[(w,h)].append((row,pixel))
        for group in groups.values():
            for start in range(0,len(group),8):
                batch=group[start:start+8]; pred=score_group(torch.cat([x[1] for x in batch]),models,device)
                for j,(row,_) in enumerate(batch):
                    vals=[float(pred[s][j]) for s in (42,137,2026)]
                    if not np.isfinite(vals).all(): raise ValueError('Nonfinite prediction')
                    results.append({'image_id':row.uuid,'mapillary_image_id':row.image_id,'city':'Tokyo','country':'Japan',
                        'lat':row.lat,'lon':row.lon,'sequence_id':row.sequence_id,'image_sha256':row.sha256,
                        'predicted_vp_score':float(np.mean(vals)),'seed_42_score':vals[0],'seed_137_score':vals[1],'seed_2026_score':vals[2]})
        print(f'{min(offset+64,1000)}/1000 scored; elapsed={time.monotonic()-started:.1f}s',flush=True)
    out=pd.DataFrame(results)
    if len(out)!=1000 or out.image_id.nunique()!=1000: raise ValueError('Prediction coverage mismatch')
    out.to_csv(OUT/'tokyo_image_predictions.csv',index=False)
    mean=float(out.predicted_vp_score.mean()); old=pd.read_csv(BASE/'city_rankings_148.csv')
    if len(old)!=148 or 'Tokyo' in set(old.city): raise ValueError('Unexpected baseline cities')
    full=old[old.image_count>=1000]; rank=int((full.mean_vp>mean).sum()+1)
    info={'city':'Tokyo','country':'Japan','images':1000,'mean_vp':mean,'median_vp':float(out.predicted_vp_score.median()),
          'sd_vp':float(out.predicted_vp_score.std()),'rank_among_cities_with_at_least_1000_images':rank,
          'city_count_in_reference':len(full)+1,'model_json_sha256':base_meta['model_json_sha256'],
          'input_sha256_checked':1000,'elapsed_seconds':round(time.monotonic()-started,2),
          'peak_cuda_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),
          'scope':'Tokyo Station 6km sample, 1 image per sequence, spatial grid sampling; model predictions, not human ratings',
          'limitations':'Japan not represented in European model training; cross-region comparisons exploratory; 10000 European images in reference are training images.'}
    (OUT/'tokyo_summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
