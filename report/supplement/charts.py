from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(sys.argv[1])
dest=Path(sys.argv[2])
def read(n):
    return pd.read_csv(root/"results/metrics"/(n+".csv"))
d=pd.read_csv(root/'data/raw/liver_FLIM_data.csv')
d['prefix']=d.name.str.extract(r"(?i)^rat(\d+)_",expand=False).fillna("unknown")
blue,green,red,gray,ink='#214FA2','#087C60','#AA332F','#596579','#122C44'
colors=[blue,green,red]
tissue=['norma','steat','fibr']
titles=['Normal','Steatosis','Fibrosis']
schemes=['Cell','Field','Prefix']
methods=['kNN','Logistic Regression','Additive Spline','RBF Logistic','Random Forest']
short=['kNN','Logistic','Spline','RBF','Forest']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8796A2','axes.titleweight':'bold','axes.titlecolor':ink,'axes.labelcolor':ink,'text.color':ink,'legend.frameon':False,'axes.axisbelow':True,'axes.grid':True,'grid.alpha':.22,'xtick.color':ink,'ytick.color':ink})
def save(n):
    plt.savefig(dest/(n+'.png'),dpi=220,bbox_inches='tight',pad_inches=.05)
    plt.close()

fig,axes=plt.subplots(2,3,figsize=(10,5.25),layout='constrained')
for j,(ax,name) in enumerate(zip(axes.flat,['a1','a2','a3','t2','t3','tm'])):
    bins=np.linspace(d[name].min(),d[name].max(),51)
    for k,color,title in zip(tissue,colors,titles):
        v=d.loc[d.data_type==k,name]
        ax.hist(v,bins,weights=np.full(len(v),100/len(v)),label=title,histtype="step",lw=1.6,color=color)
    ax.set_xlabel('$'+name[0]+'_'+name[1]+'$  '+(' (%)' if j<3 else ' (ps)'))
    if j%3==0:ax.set_ylabel('Cells in bin (% of class)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
save('distributions')

def heat(ax,z,lim,labels,xlabels,title,cm,fs=10):
    ax.grid(False)
    ax.imshow(z,cmap=cm,vmin=-lim,vmax=lim,aspect='auto')
    ax.set(yticks=range(len(z)),yticklabels=labels,xticks=range(z.shape[1]),xticklabels=xlabels,title=title)
    ax.tick_params(length=0,pad=5)
    for i,j in np.ndindex(z.shape):
        v=z[i,j]
        ax.text(j,i,f"{v:+.1f}" if np.isfinite(v) else "–",ha='center',va='center',color='white' if abs(v)>lim*.58 else ink,fontsize=fs)
    for sp in ax.spines.values():sp.set_visible(False)

a=read('amplitude_observation_sensitivity')
fig,axes=plt.subplots(1,3,figsize=(10.7,3.2),layout="constrained")
for j,(ax,sch) in enumerate(zip(axes,schemes)):
    z=a[a.Scheme==sch].pivot(index="Model",columns="Subset",values="Delta accuracy").loc[methods,["Modified fibrosis","Unmodified fibrosis","Normal and steatosis"]]
    heat(ax,z.values,a['Delta accuracy'].abs().max(),short if j==0 else ['']*5,['F changed','F other','N + S'],sch,'RdBu')
    ax.tick_params(axis='x',labelsize=9)
save('amplitude_local')

fig,axes=plt.subplots(1,3,figsize=(11,4.2),layout="constrained",sharey=True)
for j,(k,title,col,ax) in enumerate(zip(tissue,titles,colors,axes)):
    part=d.loc[d.data_type==k]
    fields=part.groupby("name")[["t2","t3"]].mean()
    pref=part.groupby("prefix")[["t2","t3"]].mean().sort_values("t3")
    ax.scatter(part.t2,part.t3,s=5,color=col,alpha=.09,linewidths=0)
    ax.scatter(fields.t2,fields.t3,s=30,c=col,edgecolors="white",lw=.6)
    ax.scatter(pref.t2,pref.t3,s=40,marker="D",edgecolors=ink,lw=.9,c="white",zorder=4)
    for (name,row),yy in zip(pref.iterrows(),np.linspace(2000,12900,len(pref))):
        ax.annotate(name.replace("unknown","?"),(row.t2,row.t3),xytext=(5270,yy),fontsize=8.5,ha="left",va="center",arrowprops=dict(arrowstyle="-",lw=.6,color=ink,alpha=.62,shrinkB=3))
    ax.set(xlim=(450,5820),ylim=(1600,13600),xticks=[1000,2000,3000,4000,5000],xlabel='$t_2$ (ps)',title=title)
    if not j:ax.set_ylabel('$t_3$ (ps)')
fig.legend([Line2D([],[],marker=m,ls='',mfc=mc,mec=ec,ms=size) for m,mc,ec,size in [('o','#c5cfd7','#c5cfd7',4),('o',gray,gray,6),('D','white',ink,6)]],['Cell','Field mean','Prefix mean within tissue  (? = unknown)'],loc='outside lower center',ncol=3)
save('centroids')

tr=read('temporal_transfer_results')
fig,axes=plt.subplots(1,2,figsize=(9.5,3.9),layout='constrained')
for j,(ax,var) in enumerate(zip(axes,['day','week'])):
    sub=tr[tr.Variable==var].pivot(index="Model",columns="Scenario",values="Score").loc[["kNN","RBF Logistic"]]
    for i,sc in enumerate(["Prefix only","Prefix + Time"]):
        z=sub[sc].values*100
        x=np.arange(2)+.18*(2*i-1)
        bars=ax.bar(x,z,width=.34,color=[blue,red][i],label=["Prefix only","Prefix and time"][i])
        for pos,v in zip(x,z):
            ax.text(pos,v-3.1,f'{v:.2f}',color='white',ha='center',va='center',fontsize=9,weight='bold',bbox=dict(facecolor=[blue,red][i],edgecolor='none',pad=.2),zorder=5)
    ax.axhline(100/3,color=gray,ls="--",lw=1.3,label="Uniform guess",zorder=0)
    if j:ax.axhline(50,color=green,lw=1.6,ls=":",label="Constant pathology",zorder=0)
    ax.set(xticks=[0,1],xticklabels=['kNN','RBF logistic'],ylim=(0,66),title=['Day exclusion','Week exclusion'][j],ylabel=['Balanced accuracy (%)','Mean pathology recall (%)'][j])
fig.legend(*axes[1].get_legend_handles_labels(),ncol=4,loc='outside lower center',fontsize=9)
save("temporal")

z=read("temporal_class_recall")
fig,axes=plt.subplots(2,2,figsize=(10,5),layout="constrained")
for i,var in enumerate(["day","week"]):
    for j,m in enumerate(["kNN","RBF Logistic"]):
        sub=z[(z.Variable==var)&(z.Model==m)]
        pivot=sub.pivot(index="Class",columns="Time",values="Decrease (pp)")
        rows=titles[i:]
        cols=sorted(pivot.columns,key=lambda x:int(x[:-1]))
        heat(axes[i,j],pivot.loc[rows,cols].values,z['Decrease (pp)'].abs().max(),rows if j==0 else ['']*len(rows),cols,f"{m}   /   {var}",'RdBu_r',9)
save("time_recall")

s=read("model_comparison")
m=s[s.Model=="kNN"].set_index('Scheme').loc[schemes]
fig,axes=plt.subplots(1,2,figsize=(10.2,3.8),layout="constrained",sharey=True)
for j,ax in enumerate(axes):
    keys=[['Balanced Accuracy','Accuracy','Macro F1'],['Normal Recall','Steatosis Recall','Fibrosis Recall']][j]
    for i,k in enumerate(keys):
        bars=ax.bar(np.arange(3)+.29*(i-1),100*m[k],width=.275,color=colors[i],label=[['BA','Accuracy','Macro F1'],titles][j][i])
        ax.bar_label(bars,fmt="%.2f",padding=2,fontsize=7.6,rotation=90)
    ax.set(xticks=range(3),xticklabels=schemes,ylim=(0,109),yticks=range(0,101,20))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.15),ncol=3,fontsize=9)
axes[0].set_ylabel('Score (%)')
save('knn_performance')
