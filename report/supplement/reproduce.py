from pathlib import Path
import sys,hashlib,json,re
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

root=Path(sys.argv[1]).resolve()
out=Path(__file__).parent
raw=root/'data/raw/liver_FLIM_data.csv'
assert hashlib.md5(raw.read_bytes()).hexdigest()=="888942b184b435425c3dc95ba054fb14"
d=pd.read_csv(raw)
oof=pd.read_csv(root/"results/metrics/oof_predictions.csv",dtype={"rat_prefix":str})
labels=['norma','steat','fibr']
models=['kNN','Logistic Regression','Additive Spline','RBF Logistic','Random Forest']
x=d[['a1','a2','a3','t2','t3','tm']].to_numpy()
y=d.data_type.to_numpy()
g=d.name.str.extract(r"(?i)^rat(\d+)_",expand=False).fillna("unknown").to_numpy()
rows=np.arange(len(d))
def split(ids,groups,n):
    for seed in range(42,1042):
        cv=(StratifiedKFold if groups is None else StratifiedGroupKFold)(n,shuffle=True,random_state=seed)
        pairs=list(cv.split(x[ids],y[ids],None if groups is None else groups[ids]))
        if all(len(np.unique(y[ids[i]]))==3 for pair in pairs for i in pair):
            return [(ids[i],ids[j]) for i,j in pairs],seed
    raise ValueError("No complete partition")
counts=[]
folds=pd.DataFrame({'row':rows})
for scheme,groups in [('Cell',None),('Field',d.name.to_numpy()),('Prefix',g),('Merged',np.where(g=='unknown','16',g))]:
    outer,seed=split(rows,groups,5)
    folds[scheme]=0
    for fold,(tr,te) in enumerate(outer,1):
        folds.loc[te,scheme]=fold
        inner,inner_seed=split(tr,groups,3)
        column=scheme+"_inner_"+str(fold)
        folds[column]=0
        for j,(a,b) in enumerate(inner,1):
            if groups is not None:assert set(groups[a]).isdisjoint(groups[b]) and set(groups[tr]).isdisjoint(groups[te])
            folds.loc[b,column]=j
            counts.append([scheme,fold,j,len(a),len(b),*[(y[b]==k).sum() for k in labels],seed,inner_seed])
        assert np.array_equal(folds[column].eq(0),folds[scheme].eq(fold))
    if scheme!="Merged":
        block=oof[oof.Scheme==scheme].sort_values("Cell position")
        np.testing.assert_array_equal(block["Outer fold"],folds[scheme])
        np.testing.assert_array_equal(block["True class"],y)
        np.testing.assert_array_equal(block.rat_prefix,g)
folds.to_csv(out/"folds.csv",index=False)
pd.DataFrame(counts,columns=["scheme","outer","inner","train","validation",*labels,"outer_seed","inner_seed"]).to_csv(out/"split_counts.csv",index=False)
print("Seeds",sorted(set(tuple(z[-2:]) for z in counts)))
block=block.reset_index(drop=True)
tr=np.flatnonzero(folds.Prefix!=5)
te=np.flatnonzero(folds.Prefix==5)
scale=StandardScaler().fit(x[tr])
idx=NearestNeighbors(n_neighbors=200).fit(scale.transform(x[tr])).kneighbors(scale.transform(x[te]),return_distance=False)
order=np.sort(labels)
votes=(y[tr][idx[:,:40],None]==order).sum(axis=1)
assert np.array_equal(order[votes.argmax(axis=1)],block.kNN.iloc[te])
print("Ties",int(((votes==votes.max(axis=1)[:,None]).sum(axis=1)>1).sum()))
flag=d.name.eq("rat9_CCl4_6w_3d_512_750nm_2%_450-490_500-550_2ch_07")
assert flag.sum()==83 and d.data_type[flag].eq("steat").all()
def score(frame,col,classes):
    return frame[col].eq(frame["True class"]).groupby(frame["True class"]).mean().loc[classes].mean()*100
sens=[]
for m in models:
    sens.append(['Prefix',m,score(block,m,labels),score(block[~flag],m,labels),block.loc[flag,m].eq('steat').sum()])
time=pd.read_csv(root/"results/metrics/temporal_predictions.csv")
for (unit,m),q in time.groupby(["Variable","Model"]):
    assert q.Cell.is_unique and np.array_equal(y[q.Cell],q["True class"])
    keep=~q.Cell.isin(rows[flag])
    assert (~keep).sum()==83
    for col in ["Prefix only","Prefix + Time"]:
        classes=labels if unit=="day" else labels[1:]
        sens.append([unit+" "+col,m,score(q,col,classes),score(q[keep],col,classes),q.loc[~keep,col].eq("steat").sum()])
s=pd.DataFrame(sens,columns=['design','model','full_pct','omitted_pct','correct_of_83'])
s["change_pp"]=s.omitted_pct-s.full_pct
s.to_csv(out/"field_sensitivity.csv",index=False)
print(s.round(4).to_string(index=False))
prefixes=np.unique(g)
draws=np.random.default_rng(42).multinomial(26,np.full(26,1/26),size=10000)
conf=np.array([[confusion_matrix(y[g==key],block.loc[g==key,m],labels=labels) for m in models] for key in prefixes])
pd.DataFrame([ [key,m,cls,*conf[i,j,k]] for i,key in enumerate(prefixes) for j,m in enumerate(models) for k,cls in enumerate(labels)],columns=['prefix','model','true',*labels]).to_csv(out/"prefix_confusions.csv",index=False)
totals=np.einsum("bg,gmij->bmij",draws,conf,optimize=True)
valid=(totals[:,0].sum(axis=-1)>0).all(axis=1)
print("Bootstrap",valid.sum(),prefixes)
pd.DataFrame(draws,columns=prefixes).assign(valid=valid).to_csv(out/"bootstrap_counts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
totals=totals[valid]
ba=(np.diagonal(totals,axis1=-2,axis2=-1)/totals.sum(axis=-1)).mean(axis=-1)
paired=pd.read_csv(root/"results/metrics/paired_model_comparison.csv")
for _,z in paired[paired.Metric=='Balanced Accuracy'].iterrows():
    delta=ba[:,models.index(z["Model A"])]-ba[:,models.index(z["Model B"])]
    np.testing.assert_allclose(np.quantile(delta,[.025,.975])*100,[z["CI lower"],z["CI upper"]],atol=1e-8)
print("All BA intervals verified")
