"""Close CLM-02 and CLM-03. Seed 42. Same features as src/longstay_model.py; no RescuerID-derived features (BAN-19)."""
import json, numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import cohen_kappa_score
SEED=42; rng=np.random.default_rng(SEED)
a=pd.read_csv('data/adoption/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len(); a['desc_words']=a.Description.fillna('').str.split().str.len()
a['name_missing']=a.Name.isna().astype(int); a['mixed_breed']=((a.Breed1==307)|(a.Breed2>0)).astype(int); a['fee_free']=(a.Fee==0).astype(int)
F=['Type','Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','State','Color1','Age','Quantity','Fee','VideoAmt','PhotoAmt','desc_len','desc_words','name_missing','mixed_breed','fee_free','Breed1','Breed2','Color2','Color3']
X=a[F]; g=a.RescuerID.values; out={}
# CLM-03: QWK random vs grouped, no rescuer features
ys=a.AdoptionSpeed.values
def qwk(split):
    o=np.zeros(len(ys))
    for tr,va in split: o[va]=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.04,random_state=SEED).fit(X.iloc[tr],ys[tr]).predict(X.iloc[va])
    q=np.quantile(o,np.cumsum(np.bincount(ys)/len(ys))[:-1]); return cohen_kappa_score(ys,np.digitize(o,q),weights='quadratic')
out['clm03_qwk_random_kfold']=round(qwk(KFold(5,shuffle=True,random_state=SEED).split(X)),4)
out['clm03_qwk_group_kfold']=round(qwk(GroupKFold(5).split(X,ys,g)),4)
# same comparison for long-stay AUC
from sklearn.metrics import roc_auc_score
y=(ys==4).astype(int)
def auc(split):
    o=np.zeros(len(y))
    for tr,va in split: o[va]=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.04,max_leaf_nodes=31,l2_regularization=1.0,random_state=SEED).fit(X.iloc[tr],y[tr]).predict_proba(X.iloc[va])[:,1]
    return o
o_r=auc(KFold(5,shuffle=True,random_state=SEED).split(X)); o_g=auc(GroupKFold(5).split(X,y,g))
out['longstay_auc_random_kfold']=round(roc_auc_score(y,o_r),4); out['longstay_auc_group_kfold']=round(roc_auc_score(y,o_g),4)
# CLM-02: top-20% vs rest, rescuer-cluster bootstrap
top=o_g>=np.quantile(o_g,0.8)
ids=pd.Series(np.arange(len(y))).groupby(g).apply(list).values
d=[]
for _ in range(1000):
    idx=np.concatenate([ids[i] for i in rng.integers(0,len(ids),len(ids))]); t=top[idx]
    d.append((y[idx][t].mean(), y[idx][~t].mean()))
d=np.array(d)
out['clm02_top20_rate']=round(y[top].mean(),4); out['clm02_rest_rate']=round(y[~top].mean(),4)
out['clm02_top20_ci95']=np.percentile(d[:,0],[2.5,97.5]).round(4).tolist(); out['clm02_rest_ci95']=np.percentile(d[:,1],[2.5,97.5]).round(4).tolist()
out['clm02_n_top']=int(top.sum())
np.save('logs/oof_longstay_gbm.npy',o_g)
print(json.dumps(out,indent=1)); json.dump(out,open('logs/claims_followup.json','w'),indent=1)
