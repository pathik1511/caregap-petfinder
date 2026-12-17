"""BUILD step 2b: fix for under-prediction on individual rescuers (CLM-06).
Cross-fitted recalibration: logistic regression on [logit(oof p), rescuer-type dummies], fit on 4 rescuer-grouped folds,
applied to the 5th. Rescuer type is the account type PetFinder.my knows at listing time (proxy here: listing count).
Then rerun the allocation with policy 'risk_recal' and compare. Seed 42.
"""
import json, numpy as np, pandas as pd, importlib.util, sys
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
SEED=42
a=pd.read_csv('data/adoption/train/train.csv'); p=np.load('logs/oof_longstay_gbm.npy')
y=(a.AdoptionSpeed==4).astype(int).values; g=a.RescuerID.values
rc=a.RescuerID.map(a.RescuerID.value_counts()); rt=np.where(rc==1,'individual',np.where(rc>=20,'large','small'))
lp=np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
Z=np.column_stack([lp,rt=='individual',rt=='large']).astype(float)
pr=np.zeros(len(y))
for tr,va in GroupKFold(5).split(Z,y,g): pr[va]=LogisticRegression().fit(Z[tr],y[tr]).predict_proba(Z[va])[:,1]
out={'auc_before':round(roc_auc_score(y,p),4),'auc_after':round(roc_auc_score(y,pr),4)}
for t in ['individual','small','large']:
    k=rt==t; out[t]={'n':int(k.sum()),'obs':round(y[k].mean(),3),'pred_before':round(p[k].mean(),3),'pred_after':round(pr[k].mean(),3)}
np.save('logs/oof_longstay_recal.npy',pr)
# allocation comparison
a['y']=y; a['rtype']=rt; a['p0']=p; a['p1']=pr
S={1:180,2:120}; ster=(a.Sterilized!=1)*a.Type.map(S)
a['ask']=((a.Vaccinated!=1)*50+(a.Dewormed!=1)*5+ster)*a.Quantity; a['escrow']=np.where(a.Age<4,ster*a.Quantity,0)
a=a[a.ask>0].reset_index(drop=True); rng=np.random.default_rng(SEED)
def alloc(m,B,col):
    o=m.sort_values(col,ascending=False); f=o[o.ask.cumsum()<=B]; t=f.ask.sum()
    return [f[f.y==1].ask.sum()/t, f[f.rtype=='individual'].ask.sum()/t, f.escrow.sum()/t,
            m[m.y==1].groupby('rtype').ask.sum().get('individual',0)/m[m.y==1].ask.sum()]
for B in [10000]:
    r={'random':[], 'risk':[], 'risk_recal':[]}
    for _ in range(200):
        m=a.sample(1250,random_state=int(rng.integers(1e9))).reset_index(drop=True)
        m['rand']=rng.random(len(m))
        r['random'].append(alloc(m,B,'rand')); r['risk'].append(alloc(m,B,'p0')); r['risk_recal'].append(alloc(m,B,'p1'))
    out[f'B={B}']={k:{n:[round(float(np.mean(np.array(v)[:,i])),3)]+np.percentile(np.array(v)[:,i],[2.5,97.5]).round(3).tolist()
                     for i,n in enumerate(['share_rm_to_long_stay','share_rm_to_individual','escrow_share','individual_share_of_long_stay_need'])} for k,v in r.items()}
print(json.dumps(out,indent=1)); json.dump(out,open('logs/match_fairness_fix.json','w'),indent=1)

# Policy risk_recal_quota: split B by rescuer type in proportion to predicted long-stay need (sum p1*ask), rank by p1 within type.
def alloc_q(m,B):
    w=(m.p1*m.ask).groupby(m.rtype).sum(); w=w/w.sum(); fs=[]
    for t,s in w.items():
        o=m[m.rtype==t].sort_values('p1',ascending=False); fs.append(o[o.ask.cumsum()<=B*s])
    f=pd.concat(fs); t=f.ask.sum()
    return [f[f.y==1].ask.sum()/t, f[f.rtype=='individual'].ask.sum()/t, f.escrow.sum()/t, t/B]
rng=np.random.default_rng(SEED); rq=[]
for _ in range(200):
    m=a.sample(1250,random_state=int(rng.integers(1e9))).reset_index(drop=True); rq.append(alloc_q(m,10000))
rq=np.array(rq)
out['B=10000']['risk_recal_quota']={n:[round(float(rq[:,i].mean()),3)]+np.percentile(rq[:,i],[2.5,97.5]).round(3).tolist()
    for i,n in enumerate(['share_rm_to_long_stay','share_rm_to_individual','escrow_share','budget_used'])}
print(json.dumps(out['B=10000']['risk_recal_quota'],indent=1)); json.dump(out,open('logs/match_fairness_fix.json','w'),indent=1)
