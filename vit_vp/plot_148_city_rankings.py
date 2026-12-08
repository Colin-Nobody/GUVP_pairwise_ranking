#!/usr/bin/env python3
"""Render the 148-city predicted VP ranking as English-only PNG images."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'output/vit_vp_10k_v8/score_148city_merged/city_rankings_148.csv'
parser=argparse.ArgumentParser()
parser.add_argument('--full-sample-only',action='store_true',help='Exclude cities with fewer than 1,000 images and recompute ranks')
args=parser.parse_args()
OUT=ROOT/'output/vit_vp_10k_v8/score_148city_merged'/('english_visualizations_1000_only' if args.full_sample_only else 'english_visualizations')
OUT.mkdir(parents=True,exist_ok=True)
data=pd.read_csv(SOURCE)
assert len(data)==148 and data['rank'].tolist()==list(range(1,149)) and data['city'].is_unique
assert np.isfinite(data.mean_vp).all() and data.image_count.gt(0).all()
if args.full_sample_only:
    data=data.loc[data.image_count>=1000].copy().reset_index(drop=True)
    data['rank']=np.arange(1,len(data)+1)
total=len(data)
data['group']=np.where(data.country.eq('China'),'China',np.where(data.country.eq('United States'),'United States','Europe'))
colors={'Europe':'#527b9c','United States':'#de8c54','China':'#9b6fb0'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})

def draw(frame,name,height,dpi=180):
    fig,ax=plt.subplots(figsize=(14,height))
    fig.subplots_adjust(left=.24,right=.89,top=.91,bottom=.075)
    y=np.arange(len(frame)); barcolors=[colors[g] for g in frame.group]
    ax.barh(y,frame.mean_vp,color=barcolors,height=.67)
    ax.invert_yaxis(); ax.set_xlim(0,7.55)
    ax.set_yticks(y,[f'{int(r.rank):>3}   {r.city}, {r.country}' for r in frame.itertuples()],fontsize=8.5)
    ax.tick_params(axis='y',length=0,pad=9); ax.set_xlabel('Mean predicted visual pollution score (VP)',labelpad=12)
    ax.set_axisbelow(True); ax.xaxis.grid(True,color='#dbe2e8',linewidth=.8)
    ax.set_xticks(np.arange(0,8,1)); ax.spines['bottom'].set_color('#aab7c1')
    for i,row in enumerate(frame.itertuples()):
        mark='*' if row.image_count<1000 else ''
        ax.text(row.mean_vp+.08,i,f'{row.mean_vp:.2f}   (n={row.image_count:,}){mark}',va='center',fontsize=8.4,color='#263340')
    fig.text(.055,.977,'CITY RANKING  |  VISUAL POLLUTION',fontsize=10,color='#5d7284',weight='bold',va='top')
    fig.text(.055,.959,f'Predicted VP scores across {total} cities  |  ranks {int(frame.iloc[0]["rank"])}–{int(frame.iloc[-1]["rank"])}',fontsize=16,weight='bold',color='#172b3b',va='top')
    fig.text(.055,.945,'Rank 1 = highest mean predicted VP  •  Three-seed DINOv3 ensemble trained on 10,000 images',fontsize=9,color='#526371',va='top')
    fig.legend(handles=[Patch(facecolor=colors[k],label=k) for k in ('Europe','United States','China')],loc='upper right',bbox_to_anchor=(.89,.932),ncol=3,frameon=False,fontsize=9)
    note=('All cities have at least 1,000 images. ' if args.full_sample_only else '* Fewer than 1,000 images. ')+'Results are VLM-derived estimates, not human ratings; cross-region comparisons are exploratory.'
    fig.text(.5,.024,note,ha='center',fontsize=8.2,color='#526371')
    fig.savefig(OUT/name,dpi=dpi,facecolor='white'); plt.close(fig)

draw(data,f'{total}_cities_full_ranking.png',height=54,dpi=160)
page_size=int(np.ceil(total/4))
for i,start in enumerate(range(0,total,page_size),1):
    draw(data.iloc[start:start+page_size],f'ranking_part_{i}.png',height=17,dpi=180)
data.to_csv(OUT/'ranking_data_english.csv',index=False)
(OUT/'figure_metadata.json').write_text(json.dumps({'source':str(SOURCE),'cities':total,'minimum_images':1000 if args.full_sample_only else 0,'ranking':'1 = highest mean predicted VP','score':'arithmetic mean of raw three-seed predictions; no rescaling','categories':'Europe / United States / China','asterisk':'fewer than 1000 images','caution':'VLM-derived estimates; cross-region comparisons exploratory'},indent=2)+'\n')
print(f'Wrote one full chart and four readable sections to {OUT}')
