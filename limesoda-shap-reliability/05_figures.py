"""Step 5 - Figures 1-5 of the manuscript (600 dpi PNG).

Figure 4 recomputes region-level SHAP profiles for SSP.460 / clay (fold 1).
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd
import shap
import torch
from catboost import CatBoostRegressor
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import cnn_predict_fn, group_shap, load_task, region_ids, train_cnn


def fig4_profiles(cache="results/figure4_profiles.json"):
    if os.path.exists(cache):
        return json.load(open(cache))
    X, y, folds, pos = load_task("SSP.460", "Clay_target")
    tr = folds != 1
    Xtr = StandardScaler().fit_transform(X[tr]).astype(np.float32)
    cat = CatBoostRegressor(verbose=0, random_state=42, iterations=200).fit(Xtr, y[tr])
    cnn = train_cnn(Xtr, y[tr], 42)
    bg = shap.kmeans(Xtr, 10).data.astype(np.float32)
    gid = region_ids(pos, 100)
    ns = 2 * (gid.max() + 1) + 2048
    ic = group_shap(cat.predict, Xtr[:20], bg, gid, ns, 0)
    inn = group_shap(cnn_predict_fn(cnn), Xtr[:20], bg, gid, ns, 0)
    out = dict(region_start=[float(pos[gid == g].min()) for g in range(gid.max() + 1)],
               cat=ic.tolist(), cnn=inn.tolist(), wl=pos.tolist(), mean_spec=X.mean(0).tolist())
    json.dump(out, open(cache, "w"))
    return out


plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#52514e',
    'axes.grid':True,'grid.color':'#e6e5e1','grid.linewidth':0.6,'savefig.dpi':600,'legend.frameon':False})
BLUE,ORANGE,AQUA,GRAY,INK='#2a78d6','#eb6834','#1baf7a','#8a8984','#0b0b0b'
m=pd.read_csv('results/merged_results.csv'); W=[10,20,50,100,200]
lab=['Single\nband']+[f'{w}' for w in W]
S=m[['raw_stability']+[f'stab_{w}' for w in W]].values
N=np.column_stack([m.raw_stability.values]+[m[f'null_{w}'].values for w in W])
x=np.arange(len(lab))
# ---------- Fig 1 ----------
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2))
a=ax[0]
for row in S: a.plot(x,row,color=BLUE,alpha=0.18,lw=0.8)
a.plot(x,S.mean(0),color=BLUE,lw=2,marker='o',ms=5,label='Contiguous spectral regions')
a.plot(x[1:],N.mean(0)[1:],color=GRAY,lw=2,marker='s',ms=5,ls='--',label='Random band groups (same sizes)')
a.fill_between(x[1:],np.percentile(N,25,0)[1:],np.percentile(N,75,0)[1:],color=GRAY,alpha=0.15,lw=0)
a.set_xticks(x); a.set_xticklabels(lab); a.set_xlabel('Aggregation width (nm or cm$^{-1}$)')
a.set_ylabel('SHAP stability\n(mean inter-fold Spearman ρ)'); a.set_ylim(0,1); a.axhline(0.7,color='#52514e',lw=0.8,ls=':')
a.text(5.1,0.71,'ρ = 0.7',fontsize=7,color='#52514e',va='bottom',ha='right')
a.legend(loc='lower right',fontsize=7.5); a.set_title('(A) Stability vs. aggregation scale',loc='left',fontsize=9.5)
b=ax[1]; d=(S-N)[:,1:]
b.boxplot(d,positions=x[1:],widths=0.5,patch_artist=True,boxprops=dict(facecolor='#cde2fb',edgecolor=BLUE),
          medianprops=dict(color=BLUE,lw=1.5),whiskerprops=dict(color=BLUE),capprops=dict(color=BLUE),flierprops=dict(marker='o',ms=3,mfc=BLUE,mec='none'))
b.axhline(0,color=INK,lw=0.8); b.set_xticks(x[1:]); b.set_xticklabels(lab[1:]); b.set_xlim(0.4,5.6)
b.set_xlabel('Aggregation width (nm or cm$^{-1}$)'); b.set_ylabel('Contiguous − random-grouping\nstability')
for xi,col in zip(x[1:],d.T): b.text(xi,col.max()+0.03,f'{(col>0).sum()}/42',ha='center',fontsize=7,color='#52514e')
b.set_title('(B) Contiguous minus random grouping',loc='left',fontsize=9.5)
plt.tight_layout(); plt.savefig('figures/Figure_1.png'); plt.close()
# ---------- Fig 2 ----------
fig,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
cols={'nm':BLUE,'cm-1':ORANGE}; names={'nm':'vis-NIR (nm)','cm-1':'MIR (cm$^{-1}$)'}
for a,yc,t in [(ax[0],'raw_stability','(A) Single bands'),(ax[1],'stab_50','(B) 50-unit regions')]:
    for u in ['nm','cm-1']:
        g=m[m.unit==u]; a.scatter(g.log_ratio,g[yc],s=28,color=cols[u],edgecolor='white',lw=0.6,label=names[u],zorder=3)
    z=np.polyfit(m.log_ratio,m[yc],1); xl=np.linspace(m.log_ratio.min(),m.log_ratio.max(),20)
    a.plot(xl,np.polyval(z,xl),color=INK,lw=1,ls='--'); r,p=pearsonr(m.log_ratio,m[yc])
    a.text(0.03,0.96,f'r = {r:.2f}',transform=a.transAxes,va='top',fontsize=8.5)
    a.set_xlabel('log$_{10}$(samples / features)'); a.set_title(t,loc='left',fontsize=9.5); a.set_ylim(0,1)
ax[0].set_ylabel('SHAP stability'); ax[0].legend(loc='lower right',fontsize=7.5)
plt.tight_layout(); plt.savefig('figures/Figure_2.png'); plt.close()
# ---------- Fig 3 ----------
o=m.sort_values('cross_agreement').reset_index(drop=True); yy=np.arange(len(o))
fig,ax=plt.subplots(1,2,figsize=(7.2,6.2),gridspec_kw={'width_ratios':[1.5,1]})
a=ax[0]
a.scatter(o.ceiling_cat,yy,marker='|',s=40,color=GRAY,label='Noise ceiling, CatBoost',zorder=2)
a.scatter(o.ceiling_cnn,yy,marker='x',s=14,color=GRAY,lw=0.8,label='Noise ceiling, 1D-CNN',zorder=2)
a.scatter(o.cnn_seed_consistency,yy,s=16,color=AQUA,edgecolor='white',lw=0.5,label='1D-CNN vs 1D-CNN (other seed)',zorder=3)
a.scatter(o.cross_agreement,yy,s=22,color=ORANGE,edgecolor='white',lw=0.5,label='CatBoost vs 1D-CNN',zorder=4)
a.set_yticks(yy); a.set_yticklabels(o.dataset+' / '+o.tgt,fontsize=6); a.set_xlim(-0.3,1.05); a.axvline(0,color=INK,lw=0.6)
a.set_xlabel('Region-level importance agreement (Spearman ρ)'); a.grid(axis='y',visible=False)
a.legend(loc='upper center',bbox_to_anchor=(0.45,-0.07),ncol=2,fontsize=7); a.set_title('(A) Agreement per task, 100-unit regions',loc='left',fontsize=9.5)
b=ax[1]; vals=[m.ceiling_cat,m.ceiling_cnn,m.cnn_seed_consistency,m.cross_agreement]
labs=['Ceiling\nCatBoost','Ceiling\n1D-CNN','CNN vs\nCNN seed','CatBoost\nvs CNN']; cc=[GRAY,GRAY,AQUA,ORANGE]
bp=b.boxplot(vals,widths=0.55,patch_artist=True,medianprops=dict(color=INK,lw=1.3),flierprops=dict(marker='o',ms=3))
for p,c in zip(bp['boxes'],cc): p.set_facecolor(c); p.set_alpha(0.35); p.set_edgecolor(c)
b.set_xticks([1,2,3,4]); b.set_xticklabels(labs,fontsize=7.5); b.set_ylim(-0.3,1.05); b.axhline(0,color=INK,lw=0.6)
b.set_ylabel('Spearman ρ'); b.set_title('(B) Summary across 42 tasks',loc='left',fontsize=9.5)
plt.tight_layout(); plt.savefig('figures/Figure_3.png'); plt.close()
# ---------- Fig 4 ----------
f=fig4_profiles(); rs=np.array(f['region_start']); c=np.array(f['cat']); n=np.array(f['cnn'])
fig,ax=plt.subplots(2,1,figsize=(7.2,4.6),sharex=True,gridspec_kw={'height_ratios':[1,1.4]})
ax[0].plot(f['wl'],f['mean_spec'],color=INK,lw=1.2); ax[0].set_ylabel('Mean reflectance'); ax[0].set_title('SSP.460, clay content (R² CatBoost 0.84, 1D-CNN 0.81)',loc='left',fontsize=9.5)
wdt=100*0.42
ax[1].bar(rs+50-wdt/2,c/c.sum(),width=wdt,color=BLUE,label='CatBoost')
ax[1].bar(rs+50+wdt/2,n/n.sum(),width=wdt,color=ORANGE,label='1D-CNN')
ax[1].set_ylabel('Share of total\n|SHAP| importance'); ax[1].set_xlabel('Wavelength (nm)'); ax[1].legend(fontsize=8)
from scipy.stats import spearmanr; ax[1].text(0.01,0.95,f'Spearman ρ = {spearmanr(c,n)[0]:.2f}',transform=ax[1].transAxes,va='top',fontsize=8)
plt.tight_layout(); plt.savefig('figures/Figure_4.png'); plt.close()
# ---------- Fig 5 ----------
h=m.sort_values('ratio',ascending=False).reset_index(drop=True)
cols5=['raw_stability','stab_20','stab_50','stab_100','null_100','cross_agreement','cnn_seed_consistency']
cl=['Stab\nband','Stab\n20','Stab\n50','Stab\n100','Random\ngroups\n100','CatBoost\nvs CNN\n100','CNN vs\nCNN seed\n100']
M=h[cols5].values
fig,ax=plt.subplots(figsize=(6.2,9))
im=ax.imshow(M,aspect='auto',cmap='Blues',vmin=0,vmax=1)
ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl,fontsize=7.5); ax.xaxis.tick_top()
ax.set_yticks(range(len(h))); ax.set_yticklabels(h.dataset+' / '+h.tgt,fontsize=6.5); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.axvline(4.5,color='white',lw=3)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=5.5,color='white' if M[i,j]>0.6 else INK)
cb=plt.colorbar(im,ax=ax,fraction=0.04,pad=0.02); cb.set_label('Spearman ρ')
plt.tight_layout(); plt.savefig('figures/Figure_5.png'); plt.close()
print('Figures written to figures/.')
