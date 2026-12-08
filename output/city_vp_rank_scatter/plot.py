from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
df = pd.read_csv(root / 'output/paper_quantitative_analysis_20261111/city_scores.csv').sort_values('image_rank')
assert len(df)==142 and df.image_rank.tolist()==list(range(1,143)) and (df.image_count==1000).all()
assert df.mean_vp.notna().all() and df.mean_vp.is_monotonic_decreasing
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
fig, ax=plt.subplots(figsize=(11,6.2))
ax.scatter(df.image_rank, df.mean_vp, s=31, color='#4c708b', alpha=.82, linewidths=0)
sel=df.iloc[[0,1,2,-3,-2,-1]]
ax.scatter(sel.image_rank,sel.mean_vp,s=48,color='#be5d43',zorder=3)
slope, intercept = np.polyfit(df.image_rank, df.mean_vp, 1)
ax.plot([1, 142], slope * np.array([1, 142]) + intercept, color='#303e49', lw=1.5, label='Linear fit', zorder=1)
ax.legend(frameon=False, loc='lower right')
# Separate margin labels avoid collisions within groups of very similar scores.
for row,y in zip(sel.itertuples(), [6.65,6.35,6.05,2.95,2.65,2.35]):
    left=row.image_rank<10
    ax.annotate(f'{row.city} ({row.image_rank}, {row.mean_vp:.2f})',xy=(row.image_rank,row.mean_vp),xytext=(20 if left else 123,y),ha='right' if left else 'left',va='center',fontsize=9,color='#933f2c',arrowprops={'arrowstyle':'-','color':'#bc8b7c','lw':.7})
median=df.mean_vp.median()
ax.axhline(median,color='#8c969d',lw=1,ls='--',zorder=0)
ax.text(135,median+.06,f'City median = {median:.2f}',color='#606b73',fontsize=9)
ax.set(xlim=(145,-2),ylim=(2.15,6.85),xlabel='City rank (higher mean VP first)',ylabel='Mean predicted VP score',title='Visual pollution scores across 142 cities')
ax.set_xticks([1,20,40,60,80,100,120,142]); ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
fig.text(.12,.025,'Each point: one city; mean of 1,000 images. Scores are model-derived.',fontsize=9,color='#505b63')
fig.tight_layout(rect=(0,.06,1,1))
for ext in ('png','pdf','svg'): fig.savefig(out/f'city_vp_rank_reversed_fit.{ext}',dpi=300)
df.to_csv(out/'city_vp_rank_data.csv',index=False,encoding='utf-8-sig')
print(sel[['city','image_rank','mean_vp']].to_string(index=False))
