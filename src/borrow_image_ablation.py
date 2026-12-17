# Does the first photo add long-stay signal? MobileNetV2 features, PCA fit inside each training fold.
import numpy as np, pandas as pd, json
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
SEED=42; rng=np.random.default_rng(SEED)
a=pd.read_csv('/root/work/data/adoption/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len(); a['desc_words']=a.Description.fillna('').str.split().str.len()
a['name_missing']=a.Name.isna().astype(int); a['mixed_breed']=((a.Breed1==307)|(a.Breed2>0)).astype(int); a['fee_free']=(a.Fee==0).astype(int)
cat=['Type','Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','State','Color1']
num=['Age','Quantity','Fee','VideoAmt','PhotoAmt','desc_len','desc_words','name_missing','mixed_breed','fee_free']
F=cat+num+['Breed1','Breed2','Color2','Color3']
z=np.load('/root/work/derived/mnv2_img1.npz'); idx={k:i for i,k in enumerate(z['ids'])}
row=np.array([idx.get(p,-1) for p in a.PetID]); has=row>=0
E=np.full((len(a),1280),np.nan,np.float32); E[has]=z['emb'][row[has]]
P=np.full((len(a),1000),np.nan,np.float32); P[has]=z['prob'][row[has]]
y=(a.AdoptionSpeed==4).astype(int).values; g=a.RescuerID.values; folds=list(GroupKFold(5).split(a,y,g))
gbm=lambda: HistGradientBoostingClassifier(max_iter=400,learning_rate=0.04,max_leaf_nodes=31,l2_regularization=1.0,random_state=SEED)
X0=a[F].astype(float).values
def run(M=None,k=32):
    o=np.zeros(len(y))
    for tr,va in folds:
        Xtr,Xva=X0[tr],X0[va]
        if M is not None:
            ok=has[tr]; pca=PCA(k,random_state=SEED).fit(M[tr][ok])
            def tf(ix):
                out=np.full((len(ix),k),np.nan); h=has[ix]; out[h]=pca.transform(M[ix][h]); return out
            Xtr=np.hstack([Xtr,tf(tr)]); Xva=np.hstack([Xva,tf(va)])
        o[va]=gbm().fit(Xtr,y[tr]).predict_proba(Xva)[:,1]
    return o
ids=pd.Series(np.arange(len(y))).groupby(g).apply(list).values
def dboot(p0,p1,n=500):
    d=[]
    for _ in range(n):
        i=np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))]); d.append(roc_auc_score(y[i],p1[i])-roc_auc_score(y[i],p0[i]))
    return np.percentile(d,[2.5,97.5]).round(4).tolist()
base=run(); res={'base':round(roc_auc_score(y,base),4),'photo_coverage':round(has.mean(),3)}
print(res,flush=True)
for name,M,k in [('+emb_pca16',E,16),('+emb_pca32',E,32),('+imagenet_probs_pca32',P,32)]:
    p=run(M,k); res[name]={'auc':round(roc_auc_score(y,p),4),'delta_ci':dboot(base,p)}; print(name,res[name],flush=True)
    np.save(f'/root/work/derived/oof_{name.strip("+")}.npy',p)
np.save('/root/work/derived/oof_base_img.npy',base)
json.dump(res,open('/root/work/logs/borrow_image_ablation.json','w'),indent=1)
