from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

out=Path(__file__).resolve().parent
src=out.parent/'paper_quantitative_analysis_20261111'/'city_scores.csv'
df=pd.read_csv(src).sort_values('image_rank').copy()
assert len(df)==142 and (df.image_count==1000).all() and df[['mean_vp','grid_equal_mean','image_rank','grid_rank']].notna().all().all()
df['rank_shift']=df.grid_rank-df.image_rank
df['score_shift']=df.grid_equal_mean-df.mean_vp
df.to_csv(out/'image_vs_grid_weighting_142cities.csv',index=False,encoding='utf-8-sig')
rho=spearmanr(df.image_rank,df.grid_rank).statistic
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(8,7))
ax.scatter(df.image_rank,df.grid_rank,s=27,c='#587a91',alpha=.75,linewidths=0)
ax.plot([1,142],[1,142],ls='--',lw=1,color='#929ba1',label='Same rank')
selected=df.nlargest(4,'rank_shift').index.union(df.nsmallest(4,'rank_shift').index)
sel=df.loc[selected]; ax.scatter(sel.image_rank,sel.grid_rank,s=44,c='#bd614a',zorder=3)
for row in sel.itertuples():
 ax.annotate(row.city,(row.image_rank,row.grid_rank),xytext=((5,-14) if row.city == 'Kozani' else (5,5)),textcoords='offset points',fontsize=8,color='#913d2c')
ax.set(xlim=(0,145),ylim=(145,0),xlabel='Image-weighted rank (1 = highest VP)',ylabel='Grid-weighted rank (1 = highest VP)',title='City ranking depends on aggregation method')
ax.set_aspect('equal');ax.grid(alpha=.14);ax.spines[['top','right']].set_visible(False)
ax.text(.03,.03,f'Spearman rho = {rho:.3f}\n|rank shift| >= 10: {(df.rank_shift.abs()>=10).sum()} / 142',transform=ax.transAxes,fontsize=9,va='bottom')
ax.legend(frameon=False,loc='upper right');fig.tight_layout()
for ext in ('png','pdf','svg'): fig.savefig(out/f'image_vs_grid_rank.{ext}',dpi=300)
print('rho',rho,'shift>=10',sum(df.rank_shift.abs()>=10),'median',df.rank_shift.abs().median(),'max',df.rank_shift.abs().max())
print(df.loc[sel.index,['city','image_rank','grid_rank','rank_shift']].to_string(index=False))
