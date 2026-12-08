#!/usr/bin/env python3
"""Create per-city symbolic-link folders for the 148-city scoring cohort."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREDICTIONS=ROOT/'output/vit_vp_10k_v8/score_148city_merged/image_predictions_148city.csv'
VIEWS=ROOT/'city_image_views'
EUROPE=Path('/media/colin/白/GUVP_archive/oecd_europe_50city_10000/images')
NEW=Path('/media/colin/白/GUVP_archive/mapillary_cn_us_202611/images')

def component(s):
    value=re.sub(r'[^A-Za-z0-9._-]+','_',s.strip()).strip('._')
    if not value or value in ('.','..'): raise ValueError(f'Invalid folder name: {s}')
    return value

def main():
    with PREDICTIONS.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=143046 or len({r['image_id'] for r in rows})!=len(rows): raise ValueError('Unexpected cohort')
    cities={(r['city'],r['country']) for r in rows}
    folders={(city,country):component(city)+'_'+component(country) for city,country in cities}
    if len(cities)!=148 or len(set(folders.values()))!=148: raise ValueError('City count or folder collision')
    counts=Counter(); created=existing=0
    VIEWS.mkdir(parents=True,exist_ok=True)
    for i,row in enumerate(rows,1):
        image_id=row['image_id']
        if not re.fullmatch(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',image_id):
            raise ValueError('Unexpected image ID')
        folder=VIEWS/folders[(row['city'],row['country'])]
        if row['cohort']=='europe_135': source=EUROPE/(image_id+'.jpg')
        elif row['cohort']=='new_cn_us': source=NEW/row['city'].replace(' ','_')/(image_id+'.jpg')
        else: raise ValueError('Unknown cohort')
        if not source.is_file(): raise FileNotFoundError(source)
        folder.mkdir(exist_ok=True)
        link=folder/(image_id+'.jpg')
        if link.is_symlink():
            if link.resolve()!=source: raise FileExistsError(f'Existing link points elsewhere: {link}')
            existing+=1
        elif link.exists(): raise FileExistsError(f'Refusing to overwrite existing file: {link}')
        else: link.symlink_to(source); created+=1
        counts[(row['city'],row['country'])]+=1
        if i%10000==0 or i==len(rows): print(f'{i}/{len(rows)} links checked or created',flush=True)
    with (VIEWS/'city_folder_index.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['city','country','image_count','folder']); writer.writeheader()
        for (city,country),count in sorted(counts.items()):
            writer.writerow({'city':city,'country':country,'image_count':count,'folder':folders[(city,country)]})
    (VIEWS/'README.txt').write_text('Each city folder contains symbolic links to the original images on the disk named 白. Keep the disk mounted. Removing a link does not delete its target, but editing through a link modifies the original. See city_folder_index.csv for image counts.\n',encoding='utf-8')
    print(json.dumps({'cities':len(counts),'images':sum(counts.values()),'created':created,'existing':existing},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
