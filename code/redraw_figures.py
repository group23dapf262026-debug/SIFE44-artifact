"""Seven-model publication figures from independently audited results.
Fig. 1 and 2 retain the team's corrected vector diagrams. Figs. 3-5 are data-driven plots.
Physical dimensions are chosen for the LNCS text width, not screen thumbnails.
"""
from pathlib import Path
import argparse, json, hashlib, shutil
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pymupdf
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'/'camera_ready'
OUT=ROOT/'generated'/'camera_ready_figures'
U=ROOT/'generated'/'tables'; MATCH=ROOT/'evidence'/'matching_balance_coverage.csv'
ORDER=['metaifd','rgcn','gat','sage','lightgbm','xgboost','rf']
LABEL=['Meta-IFD','R-GCN','GAT','GraphSAGE','LightGBM','XGBoost','RF']
Y=np.arange(7)[::-1]
BLUE='#0072B2'; ORANGE='#B44900'; BLACK='#242C36'; GRAY='#586575'; AMBER='#F4C795'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'axes.titlesize':8.9,'axes.labelsize':8.0,'xtick.labelsize':7.8,'ytick.labelsize':8.0,'axes.edgecolor':'#444950','axes.linewidth':.65,'xtick.color':'#222222','ytick.color':'#222222','pdf.fonttype':42,'ps.fonttype':42,'legend.fontsize':7.5})
def rd(n):return pd.read_csv(U/n,float_precision='round_trip')
ledger=[]
def style(ax,title,xlim,ticks,ylabels=False,separator=False):
 ax.set_title(title,loc='left',fontweight='bold',pad=4)
 ax.axvline(0,color='#606870',lw=.8,zorder=1)
 ax.grid(axis='x',color='#e3e5e8',lw=.55,zorder=0)
 if separator:
  for y in Y[:-1]:ax.axhline(y-.5,color='#f1f2f4',lw=.5,zorder=0)
 ax.set_ylim(-.55,6.55);ax.set_xlim(*xlim);ax.set_xticks(ticks);ax.set_yticks(Y)
 if ylabels:ax.set_yticklabels(LABEL)
 else:ax.tick_params(labelleft=False)
 ax.tick_params(axis='y',length=0,pad=3);ax.tick_params(axis='x',length=2.5,pad=2)
 for k in ('left','top','right'):ax.spines[k].set_visible(False)
def err(ax,fig,panel,model,contrast,y,mean,lo,hi,color,mark,fill=None,linewidth=.85,cap=1.7,ms=3.7):
 assert np.isfinite([mean,lo,hi]).all() and lo<=mean<=hi
 xlim=ax.get_xlim(); assert lo>=xlim[0]-1e-9 and hi<=xlim[1]+1e-9,(fig,panel,model,contrast,lo,hi,xlim)
 ax.errorbar(mean,y,xerr=np.array([[mean-lo],[hi-mean]]),fmt=mark,color=color,mfc=fill or color,mec=color,mew=.75,ms=ms,elinewidth=linewidth,capsize=cap,zorder=3)
 ledger.append(dict(figure=fig,panel=panel,model=model,contrast=contrast,mean=float(mean),lower=float(lo),upper=float(hi),axis_min=float(xlim[0]),axis_max=float(xlim[1])))
def handle(color,mark,label,fill=None):
 return Line2D([],[],color=color,marker=mark,ms=4,mfc=fill or color,mec=color,mew=.7,lw=1,label=label)
def write(fig,name):
 fig.savefig(OUT/name,format='pdf',metadata={'Title':'SIFE44 — '+name,'Creator':'Reproducible data plot from verified experiment outputs'})
 plt.close(fig)
def fig3():
 d=rd('07b_direct_paired_holm_7model.csv');s=rd('08b_shuffle_paired_holm_7model.csv')
 fig,axes=plt.subplots(2,2,figsize=(5.05,3.72),sharey=True)
 for j,ds in enumerate(['Phish','Ponzi']):
  ax=axes[0,j];panel='ab'[j];style(ax,f'({panel}) {ds} · Direct',(-4.3,6.8),[-3,0,3,6],j==0)
  sub=d[(d.dataset==ds)&(d.candidate=='X14_SIFE44')&(d.control=='X14_UFE12')].set_index('model');assert set(sub.index)==set(ORDER)
  for y,m in zip(Y,ORDER):
   r=sub.loc[m];err(ax,3,panel,m,'SIFE44 minus UFE12',y,r.mean_delta_pp,r.ci95_low_pp,r.ci95_high_pp,BLACK,'s')
  ax=axes[1,j];panel='cd'[j];style(ax,f'({panel}) {ds} · Shuffle',(-19,8.5),[-18,-12,-6,0,6],j==0)
  for arm,col,mk,off in [('X14_SIFE44',BLUE,'o',.17),('X14_SHUFFLED_SIFE44',ORANGE,'D',-.17)]:
   sub=s[(s.dataset==ds)&(s.candidate==arm)&(s.control=='X14')].set_index('model');assert set(sub.index)==set(ORDER)
   for y,m in zip(Y,ORDER):
    r=sub.loc[m];err(ax,3,panel,m,arm+' minus X14',y+off,r.mean_delta_pp,r.ci95_low_pp,r.ci95_high_pp,col,mk,ms=3.5)
 fig.supxlabel('Difference in test Macro-F1 (pp)',fontsize=8.2,y=.105)
 fig.legend(handles=[handle(BLACK,'s','SIFE44 vs UFE12'),handle(BLUE,'o','Aligned vs X14'),handle(ORANGE,'D','Shuffled vs X14')],loc='lower center',bbox_to_anchor=(.52,.012),ncol=3,frameon=False,handlelength=1.2,columnspacing=1.35)
 fig.subplots_adjust(left=.195,right=.986,top=.943,bottom=.19,wspace=.15,hspace=.36)
 write(fig,'Fig3_direct_shuffle.pdf')
def fig4():
 a=rd('06_ablation_group_contributions_7model.csv')
 fig,axes=plt.subplots(1,2,figsize=(5.05,3.10),sharey=True)
 groups=[('distribution20','Distribution (20)','#00855F','o',.27),('flow8','Direction (8)','#B44900','s',.09),('counterparty8','Counterparty (8)','#B45A87','^',-.09),('intensity8','Intensity (8)','#268CC1','D',-.27)]
 for j,ds in enumerate(['Phish','Ponzi']):
  ax=axes[j];panel='ab'[j]; lim=(-.8,1.85) if j==0 else (-3.5,3.5);ticks=[-.5,0,.5,1,1.5] if j==0 else [-3,-2,-1,0,1,2,3]
  style(ax,f'({panel}) {ds}',lim,ticks,j==0,True)
  for group,_,color,mk,off in groups:
   sub=a[(a.dataset==ds)&(a.removed_group==group)].set_index('model');assert set(sub.index)==set(ORDER)
   for y,m in zip(Y,ORDER):
    r=sub.loc[m];err(ax,4,panel,m,group,y+off,r.mean_delta_pp,r.mean_delta_pp-r.sd_delta_pp,r.mean_delta_pp+r.sd_delta_pp,color,mk,ms=3.2,linewidth=.8,cap=1.4)
 fig.supxlabel('Δ Macro-F1 (pp): full − removed',fontsize=8.2,y=.085)
 fig.legend(handles=[handle(c,mk,lbl) for _,lbl,c,mk,_ in groups],loc='lower center',bbox_to_anchor=(.52,.007),ncol=4,frameon=False,handlelength=1.1,columnspacing=.8,handletextpad=.4,fontsize=7.15)
 fig.subplots_adjust(left=.195,right=.986,top=.937,bottom=.20,wspace=.15)
 write(fig,'Fig4.drawio.pdf')
def fig5():
 b=pd.read_csv(MATCH,float_precision='round_trip');f=rd('03_main_paired_holm_7model.csv');m=rd('09b_activity_matching_7model_paired.csv')
 fig=plt.figure(figsize=(5.05,4.85));gs=fig.add_gridspec(2,2,height_ratios=[.94,1.32],width_ratios=[1.23,1.0],hspace=.48,wspace=.28)
 ax=fig.add_subplot(gs[0,0]);ab=fig.add_subplot(gs[0,1]);ac=fig.add_subplot(gs[1,0]);ad=fig.add_subplot(gs[1,1],sharey=ac)
 ax.set_title('(a) Activity balance',loc='left',fontweight='bold',pad=4)
 ax.axvline(.1,color='#8A939D',ls='--',lw=.8);ax.grid(axis='x',color='#e3e5e8',lw=.55);ax.set_xlim(-.025,1.85);ax.set_xticks([0,.5,1,1.5])
 for y,ds,c in [(3.2,'Phish','count'),(2.2,'Phish','value'),(.7,'Ponzi','count'),(-.3,'Ponzi','value')]:
  for before,col,fill,off in [(True,GRAY,'white',.14),(False,ORANGE,AMBER,-.14)]:
   x=b.loc[b.dataset==ds,('before' if before else 'after')+'_standardized_gap_'+c].abs().to_numpy()
   err(ax,5,'a',ds,c+(' full' if before else ' matched'),y+off,x.mean(),x.min(),x.max(),col,'o',fill,ms=3.5)
 ax.set_yticks([3.2,2.2,.7,-.3]);ax.set_yticklabels(['Count','Value','Count','Value']);ax.set_ylim(-.7,3.9)
 ax.text(-.12,3.78,'Phish',transform=ax.get_yaxis_transform(),fontweight='bold',ha='right',fontsize=7.7)
 ax.text(-.12,1.28,'Ponzi',transform=ax.get_yaxis_transform(),fontweight='bold',ha='right',fontsize=7.7)
 ax.set_xlabel('|Class-mean gap| / TRAIN SD',labelpad=2)
 for k in ('left','top','right'):ax.spines[k].set_visible(False)
 ax.tick_params(axis='y',length=0,pad=3);ax.tick_params(axis='x',length=2.5,pad=2)
 ax.legend(handles=[handle(GRAY,'o','Full TEST','white'),handle(ORANGE,'o','Matched',AMBER)],loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,handlelength=1.1,columnspacing=1.0,fontsize=7.4)
 ab.set_title('(b) Coverage',loc='left',fontweight='bold',pad=4)
 means=[];lo=[];hi=[];labs=[]
 for ds in ['Phish','Ponzi']:
  q=b[b.dataset==ds];x=q.positive_retention.to_numpy()*100;means.append(x.mean());lo.append(x.min());hi.append(x.max());cnt=((q.after_standardized_gap_count.abs()<.1)&(q.after_standardized_gap_value.abs()<.1)).sum();labs.append(f'{ds}\n{cnt}/20 balanced')
  ledger.append(dict(figure=5,panel='b',model=ds,contrast='fraud retention',mean=float(x.mean()),lower=float(x.min()),upper=float(x.max()),axis_min=0,axis_max=116))
 means=np.asarray(means);lo=np.asarray(lo);hi=np.asarray(hi)
 ab.bar([0,1],means,color=AMBER,edgecolor=ORANGE,width=.54,linewidth=.75)
 ab.errorbar([0,1],means,yerr=[means-lo,hi-means],fmt='none',ecolor=GRAY,lw=.85,capsize=2)
 for i,(v,h) in enumerate(zip(means,hi)):ab.text(i,h+3,f'{v:.1f}%',ha='center',va='bottom',fontweight='bold',fontsize=8)
 ab.set_ylim(0,116);ab.set_yticks([0,25,50,75,100]);ab.set_xticks([0,1]);ab.set_xticklabels(labs,fontsize=7.4)
 ab.set_ylabel('Fraud retained (%)',labelpad=2);ab.tick_params(axis='x',length=0,pad=3);ab.tick_params(axis='y',length=2.5,pad=2)
 for k in ('top','right'):ab.spines[k].set_visible(False)
 for a,ds,panel,lim,ticks in [(ac,'Phish','c',(-2.5,25.5),[0,5,10,15,20,25]),(ad,'Ponzi','d',(-4.2,8.6),[-2.5,0,2.5,5,7.5])]:
  style(a,'(c) Phish: balance not met' if ds=='Phish' else '(d) Ponzi',lim,ticks,a is ac)
  for table,col,fill,mk,off,kind in [(f[(f.dataset==ds)&(f.contrast=='SIFE44_minus_X14')],GRAY,'white','o',.16,'Full TEST'),(m[(m.dataset==ds)&(m.candidate=='X14_SIFE44')],ORANGE,AMBER,'D',-.16,'Matched')]:
   sub=table.set_index('model');assert set(sub.index)==set(ORDER)
   for y,model in zip(Y,ORDER):
    r=sub.loc[model];err(a,5,panel,model,kind,y+off,r.mean_delta_pp,r.mean_delta_pp-r.sd_delta_pp,r.mean_delta_pp+r.sd_delta_pp,col,mk,fill,ms=3.5)
 fig.supxlabel('Δ Macro-F1 vs X14 (pp)',fontsize=8.2,y=.077)
 fig.legend(handles=[handle(GRAY,'o','Full TEST','white'),handle(ORANGE,'D','Matched subset',AMBER),Line2D([],[],color=ORANGE,marker='|',ms=5,lw=.9,label='Whiskers: ±SD')],loc='lower center',bbox_to_anchor=(.53,.008),ncol=3,frameon=False,handlelength=1.2,columnspacing=1.1)
 fig.subplots_adjust(left=.195,right=.973,top=.95,bottom=.155)
 write(fig,'Fig5.drawio.pdf')
if __name__=='__main__':
 OUT.mkdir(parents=True,exist_ok=True)
 for n in (1,2):
  shutil.copy2(FIG/f'Fig{n}.drawio.pdf',OUT/f'Fig{n}.drawio.pdf')
  shutil.copy2(FIG/f'Fig{n}.drawio',OUT/f'Fig{n}.drawio')
 # Fig. 1 and Fig. 2 are supplied corrected editable team diagrams.
 for n in (1,2):
  assert (OUT/f'Fig{n}.drawio.pdf').exists() and (OUT/f'Fig{n}.drawio').exists()
 fig3();fig4();fig5()
 pd.DataFrame(ledger).to_csv(OUT/'PLOTTED_VALUES.csv',index=False)
 for n,name in enumerate(['Fig1.drawio.pdf','Fig2.drawio.pdf','Fig3_direct_shuffle.pdf','Fig4.drawio.pdf','Fig5.drawio.pdf'],1):
  with pymupdf.open(OUT/name) as doc:
   p=doc[0];p.get_pixmap(matrix=pymupdf.Matrix(1300/p.rect.width,1300/p.rect.width),alpha=False).save(OUT/f'Fig{n}_preview.png')
 print('Exported 5 figures;',len(ledger),'plotted mean/interval records; all limits checked.')
