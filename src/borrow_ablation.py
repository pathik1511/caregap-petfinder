# Tests ideas from the 2019 PetFinder Adoption Prediction top solutions under rescuer-grouped CV.
import numpy as np, pandas as pd, json
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
SEED=42; rng=np.random.default_rng(SEED)
a=pd.read_csv('/root/work/data/adoption/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len(); a['desc_words']=a.Description.fillna('').str.split().str.len()
a['name_missing']=a.Name.isna().astype(int); a['mixed_breed']=((a.Breed1==307)|(a.Breed2>0)).astype(int); a['fee_free']=(a.Fee==0).astype(int)
cat=['Type','Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','State','Color1']
num=['Age','Quantity','Fee','VideoAmt','PhotoAmt','desc_len','desc_words','name_missing','mixed_breed','fee_free']
F=cat+num+['Breed1','Breed2','Color2','Color3']
s=pd.read_csv('/root/work/derived/train_sentiment.csv'); m=pd.read_csv('/root/work/derived/train_meta_img1.csv')
a=a.merge(s,on='PetID',how='left').merge(m.drop(columns=['lab_top']),on='PetID',how='left')
S=['sent_score','sent_mag','n_sent','n_ent']; M=['lab_top_score','n_labels','col_frac','col_score','crop_conf','crop_imp']
y=(a.AdoptionSpeed==4).astype(int).values; g=a.RescuerID.values; folds=list(GroupKFold(5).split(a,y,g))
gbm=lambda: HistGradientBoostingClassifier(max_iter=400,learning_rate=0.04,max_leaf_nodes=31,l2_regularization=1.0,random_state=SEED)
txt=a.Description.fillna('').str.lower()
def run(cols, text=False, k=16):
    o=np.zeros(len(y))
    for tr,va in folds:
        Xtr=a.iloc[tr][cols].astype(float).values; Xva=a.iloc[va][cols].astype(float).values
        if text:
            tf=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=20000,sublinear_tf=True); sv=TruncatedSVD(k,random_state=SEED)
            Ttr=sv.fit_transform(tf.fit_transform(txt.iloc[tr])); Tva=sv.transform(tf.transform(txt.iloc[va]))
            Xtr=np.hstack([Xtr,Ttr]); Xva=np.hstack([Xva,Tva])
        o[va]=gbm().fit(Xtr,y[tr]).predict_proba(Xva)[:,1]
    return o
ids=pd.Series(np.arange(len(y))).groupby(g).apply(list).values
def dboot(p0,p1,n=500):
    d=[]
    for _ in range(n):
        i=np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))]); d.append(roc_auc_score(y[i],p1[i])-roc_auc_score(y[i],p0[i]))
    return np.percentile(d,[2.5,97.5]).round(4).tolist()
base=run(F); res={'base':round(roc_auc_score(y,base),4)}
for name,cols,text in [('+text_svd16',F,True),('+sentiment',F+S,False),('+vision_meta',F+M,False),('+all3',F+S+M,True)]:
    p=run(cols,text); res[name]={'auc':round(roc_auc_score(y,p),4),'delta_ci':dboot(base,p)}
    print(name,res[name],flush=True)
print('base',res['base']); json.dump(res,open('/root/work/logs/borrow_ablation.json','w'),indent=1)
