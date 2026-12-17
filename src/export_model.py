"""Train final long-stay GBM on all starter training rows and export it as JSON for in-browser scoring (no server, no API).
Also exports the rescuer-type recalibration (fit on out-of-fold predictions, logs/oof_longstay_gbm.npy) and a parity sample.
Seed 42. Same features and settings as src/longstay_model.py."""
import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
SEED=42
a=pd.read_csv('data/adoption/train/train.csv')
def feats(a):
    d=a.copy(); d['desc_len']=d.Description.fillna('').str.len(); d['desc_words']=d.Description.fillna('').str.split().str.len()
    d['name_missing']=d.Name.isna().astype(int); d['mixed_breed']=((d.Breed1==307)|(d.Breed2>0)).astype(int); d['fee_free']=(d.Fee==0).astype(int); return d
F=['Type','Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','State','Color1','Age','Quantity','Fee','VideoAmt','PhotoAmt','desc_len','desc_words','name_missing','mixed_breed','fee_free','Breed1','Breed2','Color2','Color3']
d=feats(a); y=(a.AdoptionSpeed==4).astype(int).values
m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.04,max_leaf_nodes=31,l2_regularization=1.0,random_state=SEED).fit(d[F],y)
# bin edges are not needed: predictors store raw-value thresholds (num_threshold)
trees=[]
for pred in m._predictors:
    n=pred[0].nodes
    trees.append({'f':n['feature_idx'].tolist(),'t':[float(x) for x in n['num_threshold']],'l':n['left'].tolist(),'r':n['right'].tolist(),
                  'leaf':n['is_leaf'].astype(int).tolist(),'v':[round(float(x),6) for x in n['value']],'mL':n['missing_go_to_left'].astype(int).tolist()})
base=float(np.ravel(m._baseline_prediction)[0])
# recalibration on OOF
p=np.load('logs/oof_longstay_gbm.npy'); rc=a.RescuerID.map(a.RescuerID.value_counts())
rt=np.where(rc==1,'individual',np.where(rc>=20,'large','small')); lp=np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
lr=LogisticRegression().fit(np.column_stack([lp,rt=='individual',rt=='large']).astype(float),y)
model={'features':F,'baseline':base,'trees':trees,'recal':{'intercept':float(lr.intercept_[0]),'coef_logit':float(lr.coef_[0][0]),
       'coef_individual':float(lr.coef_[0][1]),'coef_large':float(lr.coef_[0][2])},
       'trained_on':'PetFinder.my Adoption Prediction train.csv (14,993 listings), target AdoptionSpeed==4','seed':SEED}
json.dump(model,open('app/model.json','w'),separators=(',',':'))
# parity sample from the Kaggle test.csv (unlabelled rows, features only)
t=feats(pd.read_csv('data/adoption/test/test.csv')).sample(300,random_state=SEED)
pp=m.predict_proba(t[F])[:,1]
json.dump({'X':t[F].astype(float).values.tolist(),'p':pp.round(6).tolist()},open('logs/parity_sample.json','w'))
import os; print('model.json KB', round(os.path.getsize('app/model.json')/1024,1), 'trees', len(trees), 'baseline', base)
