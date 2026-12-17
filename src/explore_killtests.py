"""EXPLORE kill tests (2026-12-16). Seeds fixed. Tables only."""
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_squared_error, cohen_kappa_score, roc_auc_score
SEED=42
# KT1: Pawpularity from 12 photo flags
p=pd.read_csv('data/pawpularity/train.csv'); X=p.drop(columns=['Id','Pawpularity']).values; y=p.Pawpularity.values
oof=np.zeros(len(y)); base=np.zeros(len(y))
for tr,va in KFold(5,shuffle=True,random_state=SEED).split(X):
    oof[va]=Ridge(1.0).fit(X[tr],y[tr]).predict(X[va]); base[va]=y[tr].mean()
rm=lambda a,b: mean_squared_error(a,b)**0.5
print(f"KT1 Pawpularity RMSE: mean-baseline {rm(y,base):.3f}  flags-ridge {rm(y,oof):.3f}")
# KT2: AdoptionSpeed, KFold vs GroupKFold by RescuerID
a=pd.read_csv('data/adoption/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len(); a['name_missing']=a.Name.isna().astype(int)
cnt=a.RescuerID.map(a.RescuerID.value_counts()); a['rescuer_count']=cnt
feats=['Type','Age','Breed1','Breed2','Gender','Color1','Color2','Color3','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Quantity','Fee','State','VideoAmt','PhotoAmt','desc_len','name_missing','rescuer_count']
X=a[feats].values; y=a.AdoptionSpeed.values; g=a.RescuerID.values
def run(split,name):
    oof=np.zeros(len(y))
    for tr,va in split:
        m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,random_state=SEED).fit(X[tr],y[tr]); oof[va]=m.predict(X[va])
    # cut at train-distribution quantiles
    q=np.quantile(oof,np.cumsum(np.bincount(y)/len(y))[:-1]); pred=np.digitize(oof,q)
    print(f"KT2 {name}: QWK {cohen_kappa_score(y,pred,weights='quadratic'):.3f}")
    return oof
run(KFold(5,shuffle=True,random_state=SEED).split(X),'KFold (leaky across rescuers)')
oof=run(GroupKFold(5).split(X,y,g),'GroupKFold by RescuerID')
# KT3: long-stay (AdoptionSpeed==4, no adoption in 100 days) AUC, grouped
yb=(y==4).astype(int); oofb=np.zeros(len(y))
for tr,va in GroupKFold(5).split(X,yb,g):
    oofb[va]=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,random_state=SEED).fit(X[tr],yb[tr]).predict_proba(X[va])[:,1]
print(f"KT3 long-stay (no adoption by 100 days) AUC grouped {roc_auc_score(yb,oofb):.3f}, base rate {yb.mean():.3f}")
# KT4: rescuer concentration (fundraising unit)
vc=a.RescuerID.value_counts(); print(f"KT4 rescuers {len(vc)}; top 1% of rescuers hold {vc.head(int(len(vc)*0.01)).sum()/len(a):.1%} of listings; single-listing rescuers {(vc==1).mean():.1%}")
print("KT4 health: injured/serious share", round((a.Health>1).mean(),3), " vaccinated=yes", round((a.Vaccinated==1).mean(),3), " sterilized=yes", round((a.Sterilized==1).mean(),3))
