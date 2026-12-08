#!/usr/bin/env python3
"""Create archive figures for 135-city ViT and 20-city VLM VP comparisons."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import linregress, pearsonr, spearmanr, kendalltau

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/ranking_comparison_figures'
OUT.mkdir(parents=True, exist_ok=True)
Q3 = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116/score_135city_qwen3/image_predictions.csv'
Q25 = ROOT / 'output/vit_vp_10k_v8/score_135city/image_predictions.csv'
VLM = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116/sources/output/qwen_compare/result/per_image_score_comparison.csv'
MANIFEST = ROOT / 'output/vit_vp_qwen3_10k_v8_20261116/sources/data/vlm_hpc_10k/manifest_10000.csv'

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                     'svg.fonttype':'none','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.linewidth':0.8,'legend.frameon':False,
                     'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
COLORS={'qwen25':'#376996','qwen3':'#C65D3B','neutral':'#666666'}

def save(fig, stem):
    fig.savefig(OUT/f'{stem}.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT/f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(OUT/f'{stem}.svg', bbox_inches='tight')
    plt.close(fig)

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def corrs(x, y):
    return {'pearson_r':float(pearsonr(x,y).statistic), 'spearman_rho':float(spearmanr(x,y).statistic),
            'kendall_tau':float(kendalltau(x,y).statistic)}

def ranking_figure(city, mean_col, rank_col, label, color, stem):
    d=city.sort_values(rank_col).reset_index(drop=True).copy()
    x=d[rank_col].to_numpy(float); y=d[mean_col].to_numpy(float)
    fit=linregress(x,y); line=fit.intercept+fit.slope*x
    d['linear_fit_vp']=line
    d['fit_residual_vp']=y-line
    # Select the three largest absolute residuals among ranks 1–20 and 116–135.
    high_idx=d.loc[d[rank_col].le(20),'fit_residual_vp'].abs().nlargest(3).index.tolist()
    low_idx=d.loc[d[rank_col].gt(115),'fit_residual_vp'].abs().nlargest(3).index.tolist()
    d['highlight_group']=''
    d.loc[high_idx,'highlight_group']='High VP: largest fit deviation'
    d.loc[low_idx,'highlight_group']='Low VP: largest fit deviation'
    fig,ax=plt.subplots(figsize=(8.0,5.2),layout='constrained')
    ax.scatter(x,y,s=17,alpha=.66,color='#b8c2cc',edgecolors='white',linewidths=.25,zorder=2,label='Other cities')
    ax.plot(x,line,color='#222222',lw=1.7,label=f'Linear fit: y={fit.slope:.4f}x+{fit.intercept:.2f}; R²={fit.rvalue**2:.3f}',zorder=1)
    high_color='#B23A48'; low_color='#256D85'
    ax.scatter(d.loc[high_idx,rank_col],d.loc[high_idx,mean_col],s=52,color=high_color,edgecolors='white',linewidths=.7,zorder=4,label='High VP: 3 largest residuals')
    ax.scatter(d.loc[low_idx,rank_col],d.loc[low_idx,mean_col],s=52,color=low_color,edgecolors='white',linewidths=.7,zorder=4,label='Low VP: 3 largest residuals')
    ax.set(xlim=(0,136),xlabel='City rank by VP (highest → lowest; rank 1 at left)',ylabel='Mean image-level VP score (0–10)',
           title=f'{label}: equally weighted city means (135 cities; 135,000 images)')
    ax.set_xticks([1,25,50,75,100,125,135])
    ax.legend(loc='upper right',fontsize=7.2,ncol=1)
    ax.text(.015,.025,'Each city: arithmetic mean of 1,000 image predictions. Trend is descriptive; rank is defined from these means.',
            transform=ax.transAxes,fontsize=7,color='#444444',va='bottom')
    for j,i in enumerate(high_idx):
        ax.annotate(d.loc[i,'city'],(x[i],y[i]),xytext=(13,15-15*j),textcoords='offset points',fontsize=7,
                    color=high_color,fontweight='bold',zorder=5)
    for j,i in enumerate(low_idx):
        ax.annotate(d.loc[i,'city'],(x[i],y[i]),xytext=(-55,40-15*j),textcoords='offset points',fontsize=7,
                    color=low_color,fontweight='bold',ha='right',zorder=5)
    d.to_csv(OUT/f'{stem}_residuals.csv',index=False)
    save(fig,stem)
    return {'n_cities':len(d),'n_images':int(d.image_count.sum()),'slope_score_per_rank':float(fit.slope),
            'intercept':float(fit.intercept),'r_squared':float(fit.rvalue**2),'direction':'rank 1 is highest VP; left to right VP decreases',
            'highlight_rule':'top 3 absolute vertical residuals among ranks 1–20; bottom 3 among ranks 116–135',
            'highlight_cities':d[d.highlight_group.ne('')][['city',rank_col,mean_col,'fit_residual_vp','highlight_group']].to_dict('records')}

def corr_figure(df,xcol,ycol,xlabel,ylabel,title,stem,stats_label,highlight_city_names=False):
    d=df.copy()
    x=d[xcol].to_numpy(float); y=d[ycol].to_numpy(float)
    fit=linregress(x,y); xx=np.linspace(np.nanmin(x),np.nanmax(x),200)
    d['ols_fitted_y']=fit.intercept+fit.slope*x
    d['ols_vertical_residual']=y-d['ols_fitted_y']
    fig,ax=plt.subplots(figsize=(7.8,6.1),layout='constrained')
    ax.scatter(x,y,s=30,alpha=.72,color='#9AAABD',edgecolor='white',linewidth=.4,zorder=2,label='Other cities')
    ax.plot(xx,fit.intercept+fit.slope*xx,color='#555555',lw=1.7,zorder=1)
    highlights=[]
    if highlight_city_names:
        pos=d['ols_vertical_residual'].nlargest(5).index.tolist()
        neg=d['ols_vertical_residual'].nsmallest(5).index.tolist()
        pos_color='#B23A48'; neg_color='#256D85'
        ax.scatter(d.loc[pos,xcol],d.loc[pos,ycol],s=66,color=pos_color,edgecolors='white',linewidth=.8,zorder=4,label='Above fit: 5 largest residuals')
        ax.scatter(d.loc[neg,xcol],d.loc[neg,ycol],s=66,color=neg_color,edgecolors='white',linewidth=.8,zorder=4,label='Below fit: 5 most negative residuals')
        offsets={
            'Perugia':(-52,20),'Athens':(10,14),'Glasgow':(12,22),'Kozani':(-50,-25),'Thessaloniki':(12,-18),
            'Prague':(15,-25),'Stockholm':(-65,-18),'Florence':(90,-40),'Vienna':(55,12),'Lille':(-65,-28),
            'Perugia':(-58,30),'Athens':(-48,14),'Glasgow':(22,42),'Kozani':(-58,-35),'Thessaloniki':(35,-38),
            'Berlin':(20,35),'Brussels':(20,20),'Zagreb':(-58,12),'Tallinn':(20,-30),'Edinburgh':(-65,20),
            'Munich':(12,-28),'Rome':(12,-15),'Paris':(-48,18),'Krakow':(-48,-20),'Madrid':(12,15),'Oslo':(12,15),'Zurich':(-45,-15)}
        if len(d)==20:
            offsets['Stockholm']=(20,24)
            offsets['Tallinn']=(22,28)
        else:
            offsets['Lille']=(-35,-50)
            offsets['Stockholm']=(35,-60)
        for ix in pos:
            row=d.loc[ix]; name=row.get('city',str(ix)); off=offsets.get(name,(9,10))
            ax.annotate(name,(row[xcol],row[ycol]),xytext=off,textcoords='offset points',fontsize=8,
                        color=pos_color,fontweight='bold',zorder=5,
                        arrowprops={'arrowstyle':'-','color':pos_color,'lw':.65,'shrinkA':2,'shrinkB':5})
            highlights.append({'city':name,'country':row.get('country',''),'residual':float(row['ols_vertical_residual']),'group':'above_fit'})
        for ix in neg:
            row=d.loc[ix]; name=row.get('city',str(ix)); off=offsets.get(name,(9,10))
            ax.annotate(name,(row[xcol],row[ycol]),xytext=off,textcoords='offset points',fontsize=8,
                        color=neg_color,fontweight='bold',zorder=5,
                        arrowprops={'arrowstyle':'-','color':neg_color,'lw':.65,'shrinkA':2,'shrinkB':5})
            highlights.append({'city':name,'country':row.get('country',''),'residual':float(row['ols_vertical_residual']),'group':'below_fit'})
        d.to_csv(OUT/f'{stem}_residuals.csv',index=False)
        ax.legend(loc='upper left',fontsize=7.2)
    ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
    ax.text(.98,.04,stats_label,transform=ax.transAxes,ha='right',va='bottom',fontsize=8,
            bbox={'boxstyle':'round,pad=.35','facecolor':'white','edgecolor':'none','alpha':.96})
    save(fig,stem)
    return {'ols_slope':float(fit.slope),'ols_intercept':float(fit.intercept),'r_squared':float(fit.rvalue**2),
            'residual_definition':'observed Qwen3→ViT city mean minus OLS fitted value from Qwen2.5→ViT city mean',
            'highlight_rule':'five largest positive and five most negative vertical residuals across all 135 cities' if highlight_city_names else None,
            'highlight_cities':highlights}

def main():
    q3=pd.read_csv(Q3,dtype={'image_id':str}); q25=pd.read_csv(Q25,dtype={'image_id':str})
    assert len(q3)==len(q25)==135000 and q3.image_id.is_unique and q25.image_id.is_unique
    pair=q25[['image_id','city','country','predicted_vp_score']].merge(
        q3[['image_id','city','country','predicted_vp_score']],on='image_id',suffixes=('_qwen25','_qwen3'),validate='one_to_one')
    assert (pair.city_qwen25==pair.city_qwen3).all() and (pair.country_qwen25==pair.country_qwen3).all()
    c25=pair.groupby(['city_qwen25','country_qwen25'],as_index=False).agg(image_count=('image_id','size'),mean_vp_qwen25=('predicted_vp_score_qwen25','mean')).rename(columns={'city_qwen25':'city','country_qwen25':'country'})
    c3=pair.groupby(['city_qwen3','country_qwen3'],as_index=False).agg(image_count=('image_id','size'),mean_vp_qwen3=('predicted_vp_score_qwen3','mean')).rename(columns={'city_qwen3':'city','country_qwen3':'country'})
    c25['rank_qwen25']=c25.mean_vp_qwen25.rank(ascending=False,method='average').astype(int)
    c3['rank_qwen3']=c3.mean_vp_qwen3.rank(ascending=False,method='average').astype(int)
    assert len(c25)==len(c3)==135 and c25.image_count.eq(1000).all() and c3.image_count.eq(1000).all()
    city=c25.merge(c3,on=['city','country'],suffixes=('_qwen25','_qwen3'),validate='one_to_one')
    city.to_csv(OUT/'city_means_135.csv',index=False)
    rankfit25=ranking_figure(c25,'mean_vp_qwen25','rank_qwen25','Qwen2.5→ViT',COLORS['qwen25'],'qwen25_vit_city_ranking_135')
    rankfit3=ranking_figure(c3,'mean_vp_qwen3','rank_qwen3','Qwen3→ViT',COLORS['qwen3'],'qwen3_vit_city_ranking_135')
    scorecorr=corrs(city.mean_vp_qwen25,city.mean_vp_qwen3)
    r25=city.rank_qwen25.to_numpy(); r3=city.rank_qwen3.to_numpy(); rankcorr=corrs(r25,r3)
    displacement=np.abs(r25-r3)
    txt=f"n=135 cities\nPearson r={scorecorr['pearson_r']:.3f}\nSpearman ρ={scorecorr['spearman_rho']:.3f}\nKendall τ={rankcorr['kendall_tau']:.3f}\nMedian |rank shift|={np.median(displacement):.0f}"
    city_fit=corr_figure(city,'mean_vp_qwen25','mean_vp_qwen3','Qwen2.5→ViT city mean VP','Qwen3→ViT city mean VP',
                '135-city ViT prediction agreement', 'vit_135city_score_agreement',txt,highlight_city_names=True)
    city[['city','country','rank_qwen25','rank_qwen3','mean_vp_qwen25','mean_vp_qwen3']].to_csv(OUT/'city_rank_agreement_135.csv',index=False)

    vlm=pd.read_csv(VLM,dtype={'image_id':str}); manifest=pd.read_csv(MANIFEST,dtype={'uuid':str})
    vlm['uuid']=vlm.image_id.str.removesuffix('.jpg')
    assert len(vlm)==len(manifest)==10000 and vlm.uuid.is_unique and manifest.uuid.is_unique
    v=vlm.merge(manifest[['uuid','city','country']],on='uuid',how='inner',validate='one_to_one')
    assert len(v)==10000 and v.city.nunique()==20 and v.groupby('city').size().eq(500).all()
    cv=v.groupby(['city','country'],as_index=False).agg(image_count=('uuid','size'),mean_vp_qwen25=('visual_pollution_score_0_10_qwen25','mean'),mean_vp_qwen3=('visual_pollution_score_0_10_qwen3','mean'))
    cv['rank_qwen25']=cv.mean_vp_qwen25.rank(ascending=False,method='average').astype(int)
    cv['rank_qwen3']=cv.mean_vp_qwen3.rank(ascending=False,method='average').astype(int)
    cv.to_csv(OUT/'city_means_20_vlm.csv',index=False)
    vs=corrs(cv.mean_vp_qwen25,cv.mean_vp_qwen3)
    vr=corrs(cv.rank_qwen25,cv.rank_qwen3); vd=np.abs(cv.rank_qwen25-cv.rank_qwen3)
    vtxt=f"n=20 cities; 10,000 images\nPearson r={vs['pearson_r']:.3f}\nSpearman ρ={vs['spearman_rho']:.3f}\nKendall τ={vr['kendall_tau']:.3f}\nMedian |rank shift|={np.median(vd):.0f}"
    vlm_fit=corr_figure(cv,'mean_vp_qwen25','mean_vp_qwen3','Qwen2.5-VL city mean VP (0–10)','Qwen3-VL city mean VP (0–10)',
                '20-city VLM teacher-label agreement', 'vlm_20city_score_agreement',vtxt,highlight_city_names=True)
    cv[['city','country','rank_qwen25','rank_qwen3','mean_vp_qwen25','mean_vp_qwen3','image_count']].to_csv(OUT/'city_rank_agreement_20_vlm.csv',index=False)

    result={'input_sha256':{'qwen3_vit_image_predictions.csv':sha256(Q3),'qwen25_vit_image_predictions.csv':sha256(Q25),
                            'qwen25_qwen3_vlm_per_image_comparison.csv':sha256(VLM),'vlm_image_manifest_10000.csv':sha256(MANIFEST)},
            'scope_135_vit':{'images':len(pair),'cities':len(city),'images_per_city':1000,'city_agreement_fit':city_fit,
             'mean_score_correlations':scorecorr,'rank_correlations':rankcorr,
             'rank_displacement':{'median_absolute':float(np.median(displacement)),'mean_absolute':float(np.mean(displacement)),'max_absolute':int(displacement.max()),'exact_same_rank_cities':int((displacement==0).sum())},
             'ranking_trend_fits':{'qwen25_vit':rankfit25,'qwen3_vit':rankfit3}},
            'scope_20_vlm':{'images':len(v),'cities':len(cv),'images_per_city':500,'city_agreement_fit':vlm_fit,
             'mean_score_correlations':vs,'rank_correlations':vr,
             'rank_displacement':{'median_absolute':float(np.median(vd)),'mean_absolute':float(np.mean(vd)),'max_absolute':int(vd.max()),'exact_same_rank_cities':int((vd==0).sum())},
             'score_direction':'higher normalized 0–10 score = more visually polluted under the V8 teacher ranking'},
            'caveats':['Descriptive agreement between model-derived predictions/labels, not validation against human ground truth.',
                       'The 135-city ViT cohort includes the 10,000 teacher-training images, so those predictions are not independent test data.',
                       'The 20-city VLM comparison is based on the shared V8 pairwise-ranking scores and 500 sampled images per city; model scores are separately normalized within each model run.']}
    (OUT/'correlation_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    report=f'''# VP 城市排名图与模型一致性记录\n\n生成日期：2026-11-17\n\n## 数据范围\n\n135 城 ViT 结果共 **135,000 张**（135 城×1,000），Qwen2.5→ViT 和 Qwen3→ViT 使用相同图片 ID，并核对城市/国家一致。每城 VP 均值对 1,000 张图片等权。这里的「13500」按已有清单核实为 135,000。20 城 VLM 结果为 **10,000 张**（20 城×500），VLM逐图 ID 与图像清单 UUID 一对一匹配。高分表示模型判为更高视觉污染。\n\n## 图件\n\n### Qwen3→ViT：135 城等权均值排名\n\n![Qwen3 ViT ranking](qwen3_vit_city_ranking_135.png)\n\n### Qwen2.5→ViT：135 城等权均值排名\n\n![Qwen2.5 ViT ranking](qwen25_vit_city_ranking_135.png)\n\n### 两个 ViT：135 城逐城市分数一致性\n\n![135-city ViT agreement](vit_135city_score_agreement.png)\n\n正残差表示 Qwen3→ViT 城市均值高于由 Qwen2.5→ViT 均值预测的拟合值，负残差表示低于拟合值。两种颜色分别标记全部城市中正残差最大的5城和负残差最小的5城（20城图亦同）。\n\n城市均值 Pearson r={scorecorr['pearson_r']:.4f}，Spearman ρ={scorecorr['spearman_rho']:.4f}；城市名次 Spearman ρ={rankcorr['spearman_rho']:.4f}、Kendall τ={rankcorr['kendall_tau']:.4f}。名次绝对变化中位数 {np.median(displacement):.0f} 位，平均 {np.mean(displacement):.2f} 位，最大 {int(displacement.max())} 位。\n\n### 两个 VLM：20 城逐城市标签均值一致性\n\n![20-city VLM agreement](vlm_20city_score_agreement.png)\n\n城市均值 Pearson r={vs['pearson_r']:.4f}，Spearman ρ={vs['spearman_rho']:.4f}；城市名次 Spearman ρ={vr['spearman_rho']:.4f}、Kendall τ={vr['kendall_tau']:.4f}。名次绝对变化中位数 {np.median(vd):.0f} 位，平均 {np.mean(vd):.2f} 位，最大 {int(vd.max())} 位。\n\n## 趋势拟合说明\n\n两张排名图叠加了 VP 均值对排名的线性最小二乘拟合线。由于排名本身按 VP 均值排序，该趋势是描述性展示，不能作为独立模型拟合或验证证据。\n\n## 解释边界\n\n所有相关性均描述模型预测或模型生成标签之间的排序一致性，不是相对人类感知的准确性。135 城 ViT 图像集合含有两套模型各自的 10,000 张训练图片，因此不能称为完全独立测试。20 城 VLM 的 Qwen2.5 与 Qwen3 分数各自在相应成对比较图中归一化；均值相关性用于城市排序对照，不意味着两个分数刻度完全可互换。\n\n## 输入文件 SHA-256\n\n见 `correlation_summary.json` 的 `input_sha256` 字段；脚本运行时逐文件计算。\n\n## 文件\n\n- 图：同名 `.png`（300 dpi）、`.pdf`、`.svg`。\n- 数据：`city_means_135.csv`、`city_rank_agreement_135.csv`、`vit_135city_score_agreement_residuals.csv`、`city_means_20_vlm.csv`、`city_rank_agreement_20_vlm.csv`、`vlm_20city_score_agreement_residuals.csv`。\n- 指标：`correlation_summary.json`。\n- 复现脚本：`vit_vp/make_vp_ranking_comparison_figures.py`。\n'''
    (OUT/'VP_CITY_RANKING_FIGURE_LOG.md').write_text(report,encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    print('OUTPUT',OUT)

if __name__=='__main__': main()
