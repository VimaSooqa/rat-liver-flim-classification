from pathlib import Path
import numpy as np
import pandas as pd
import sys, time,itertools, json
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

def eval_models(x,y,train,test,method):
    t=time.perf_counter()
    a,b=x[train],x[test]
    target=y[train]
    if method!='Forest':
        scale=StandardScaler().fit(a)
        a,b=scale.transform(a),scale.transform(b)
    def score(p):
        return balanced_accuracy_score(y[test],p)
    def lr(a,b,c,weight):
        model=LogisticRegression(C=c,class_weight=weight,max_iter=3000).fit(a,target)
        return score(model.predict(b))
    results=[]
    if method=='kNN':
        d,idx=NearestNeighbors(n_neighbors=200).fit(a).kneighbors(b)
        classes=np.unique(y)
        votes=(target[idx][:,:,None]==classes).astype(float)
        assert np.all(d>0)
        for w in [1,1/d[:,:,None]]:
            totals=np.cumsum(votes*w,axis=1)
            for k in range(200):
                results.append(score(classes[totals[:,k].argmax(axis=1)]))
    if method=='Linear':
        for c in np.logspace(-4,4,17):
            for w in [None,'balanced']:results.append(lr(a,b,c,w))
    if method=='Spline':
        for degree,k,c,w in itertools.product([1,2,3],[2,3,5,7,9],np.logspace(-4,5,10),[None,'balanced']):
            trans=SplineTransformer(n_knots=k,degree=degree,knots='quantile',include_bias=False).fit(a)
            results.append(lr(trans.transform(a),trans.transform(b),c,w))
    if method=='RBF':
        for size,g in itertools.product([32,64,128,256],[.003,.01,.03,.1,.3,1,3]):
            trans=Nystroem(n_components=size,gamma=g,random_state=42).fit(a)
            u,v=trans.transform(a),trans.transform(b)
            for c,w in itertools.product(np.logspace(-3,3,7),[None,'balanced']):
                results.append(lr(u,v,c,w))
    if method=='Forest':
        for depth,leaf,features,w in itertools.product([6,12,None],[1,5,20,50],['sqrt',1.0],[None,'balanced']):
            rf=RandomForestClassifier(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,max_features=features,class_weight=w,random_state=42,n_jobs=1)
            results.append(score(rf.fit(a,target).predict(b)))
    return len(results),time.perf_counter()-t

if __name__=="__main__":
    d=pd.read_csv(sys.argv[1])
    x=d[['a1','a2','a3','t2','t3','tm']].to_numpy()
    y=d.data_type.to_numpy()
    g=d.name.str.extract(r'(?i)^rat(\d+)_',expand=False).fillna("unknown").to_numpy()
    tr,_=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,g))
    a,b=next(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(x[tr],y[tr],g[tr]))
    print(len(a),len(b),flush=True)
    records=[]
    with threadpool_limits(1):
        for method in ['kNN','Linear','Spline','RBF','Forest']:
            n,seconds=eval_models(x,y,tr[a],tr[b],method)
            print(method,n,seconds,flush=True)
            records.append(dict(model=method,candidates=n,seconds=seconds))
    pd.DataFrame(records).to_csv(Path(__file__).with_name("timing.csv"),index=False)
