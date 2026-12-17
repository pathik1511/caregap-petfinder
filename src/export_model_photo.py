"""Long-stay GBM with first-photo features, exported for in-browser scoring.
Photo features: MobileNetV2 (ImageNet) 1280-d pooled embedding -> PCA 16 (PCA fit on all training photos for the final model;
the validation in src/borrow_image_ablation.py fits PCA inside each training fold). Listings without a photo get NaN, which the
trees route by their learned missing-value branch. Recalibration by rescuer type is fit on rescuer-grouped out-of-fold predictions."""
import json, os, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
SEED=42; os.chdir('/root/work')
a=pd.read_csv('data/adoption/train/train.csv')
a['desc_len']=a.Description.fillna('').str.len(); a['desc_words']=a.Description.fillna('').str.split().str.len()
a['name_missing']=a.Name.isna().astype(int); a['mixed_breed']=((a.Breed1==307)|(a.Breed2>0)).astype(int); a['fee_free']=(a.Fee==0).astype(int)
F=['Type','Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','State','Color1','Age','Quantity','Fee','VideoAmt','PhotoAmt','desc_len','desc_words','name_missing','mixed_breed','fee_free','Breed1','Breed2','Color2','Color3']
z=np.load('derived/mnv2_img1.npz'); idx={k:i for i,k in enumerate(z['ids'])}
row=np.array([idx.get(p,-1) for p in a.PetID]); has=row>=0
E=np.zeros((len(a),1280),np.float32); E[has]=z['emb'][row[has]].astype(np.float32)
K=16; pca=PCA(K,random_state=SEED).fit(E[has]); I=np.full((len(a),K),np.nan); I[has]=pca.transform(E[has])
IMG=[f'img_pc{i+1}' for i in range(K)]
X=np.hstack([a[F].astype(float).values,I]); y=(a.AdoptionSpeed==4).astype(int).values
m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.04,max_leaf_nodes=31,l2_regularization=1.0,random_state=SEED).fit(X,y)
trees=[{'f':n['feature_idx'].tolist(),'t':[float(x) for x in n['num_threshold']],'l':n['left'].tolist(),'r':n['right'].tolist(),
        'leaf':n['is_leaf'].astype(int).tolist(),'v':[round(float(x),6) for x in n['value']],'mL':n['missing_go_to_left'].astype(int).tolist()} for n in (p[0].nodes for p in m._predictors)]
p=np.load('derived/oof_emb_pca16.npy'); rc=a.RescuerID.map(a.RescuerID.value_counts())
rt=np.where(rc==1,'individual',np.where(rc>=20,'large','small')); lp=np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
lr=LogisticRegression().fit(np.column_stack([lp,rt=='individual',rt=='large']).astype(float),y)
model={'features':F+IMG,'baseline':float(np.ravel(m._baseline_prediction)[0]),'trees':trees,
       'recal':{'intercept':float(lr.intercept_[0]),'coef_logit':float(lr.coef_[0][0]),'coef_individual':float(lr.coef_[0][1]),'coef_large':float(lr.coef_[0][2])},
       'photo':{'model':'photo/mnv2_emb.onnx','input':[224,224,3],'preprocess':'RGB resized to 224x224, scaled to [-1,1]','pca_mean':[round(float(v),5) for v in pca.mean_],
                'pca_components':[[round(float(v),5) for v in c] for c in pca.components_]},
       'trained_on':'PetFinder.my Adoption Prediction train.csv (14,993 listings) and first photos, target AdoptionSpeed==4','seed':SEED}
os.makedirs('app_v2',exist_ok=True); json.dump(model,open('app_v2/model_photo.json','w'),separators=(',',':'))
# parity sample: 300 training rows with photos (features only, plus the PetID so the browser test can load the same photo)
rs=np.random.default_rng(SEED); s=rs.choice(np.where(has)[0],300,replace=False)
json.dump({'pet':a.PetID.values[s].tolist(),'Xtab':a[F].astype(float).values[s].tolist(),'img':I[s].round(6).tolist(),'p':m.predict_proba(X[s])[:,1].round(6).tolist()},open('logs/parity_sample_photo.json','w'))
print('model.json KB',round(os.path.getsize('app_v2/model.json')/1024),'trees',len(trees),'no-photo share',round(1-has.mean(),3))
