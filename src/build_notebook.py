import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s)); code=lambda s:C.append(nbf.v4.new_code_cell(s))
md("""# CareGap: priced care asks and a fair sponsor match for rescue pets
Notebook for the PetFinder.my AI Fur Good hackathon. It reproduces every number in the writeup from the PetFinder.my Adoption Prediction data.

1. Care gap: which listings miss vaccination, deworming or sterilisation, priced at SPCA Selangor clinic rates.
2. Long-stay model: the chance a pet is still unadopted after 100 days, validated with rescuer-grouped cross-validation.
3. Calibration and error analysis by rescuer type, and the recalibration fix.
4. Sponsor match replay: how a fixed monthly match budget is allocated, compared with first come, first served.
5. Export to the browser app and a parity check.

All seeds are fixed (42). No live PetFinder.my data is used.""")
code("""import os, json, numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
SEED = 42; rng = np.random.default_rng(SEED)
import glob
CANDIDATES = sorted(glob.glob('/kaggle/input/**/train/train.csv', recursive=True)) + ['data/adoption/train/train.csv', '../data/adoption/train/train.csv']
PATH = next(p for p in CANDIDATES if os.path.exists(p) and 'adoption' in p.lower() or p.endswith('adoption/train/train.csv') and os.path.exists(p))
a = pd.read_csv(PATH); print(PATH, a.shape)""")
md("## 1. Care gap\nCare fields: 1 = yes, 2 = no, 3 = not sure. \"Not sure\" counts as a gap and is flagged for a vet check. Prices: SPCA Selangor clinic list (2022-11-30): vaccination RM50, deworming RM5, cat sterilisation RM120, dog RM180. One vaccine shot is priced (conservative).")
code("""ster = (a.Sterilized != 1) * a.Type.map({1: 180, 2: 120})
a['ask'] = ((a.Vaccinated != 1) * 50 + (a.Dewormed != 1) * 5 + ster) * a.Quantity
a['escrow'] = np.where(a.Age < 4, ster * a.Quantity, 0)
print('listings with a care gap:', round((a.ask > 0).mean(), 3))
print('total care gap at NGO prices: RM', int(a.ask.sum()), 'for', int(a.Quantity.sum()), 'animals')
print('under 4 months and unsterilised (sterilisation money held):', round(((a.Age < 4) & (a.Sterilized != 1)).mean(), 3))
print('mean AdoptionSpeed, no gap vs gap (confounded by age, not causal):', a.groupby(a.ask > 0).AdoptionSpeed.mean().round(2).to_dict())""")
md("## 2. Long-stay model\nTarget: AdoptionSpeed == 4 (no adoption within 100 days). Features are listing fields only. Features derived from RescuerID counts are excluded because they are computed over all listings, including later ones. Validation: 5-fold GroupKFold by RescuerID, so a rescuer's listings never appear in both train and validation.")
code("""a['desc_len'] = a.Description.fillna('').str.len(); a['desc_words'] = a.Description.fillna('').str.split().str.len()
a['name_missing'] = a.Name.isna().astype(int); a['mixed_breed'] = ((a.Breed1 == 307) | (a.Breed2 > 0)).astype(int); a['fee_free'] = (a.Fee == 0).astype(int)
cat = ['Type','Gender','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','State','Color1']
num = ['Age','Quantity','Fee','VideoAmt','PhotoAmt','desc_len','desc_words','name_missing','mixed_breed','fee_free']
F = cat + num + ['Breed1','Breed2','Color2','Color3']
y = (a.AdoptionSpeed == 4).astype(int).values; g = a.RescuerID.values
folds = list(GroupKFold(5).split(a, y, g))
def oof(make, X, splits=folds):
    o = np.zeros(len(y))
    for tr, va in splits: o[va] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return o
gbm_make = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED)
p_lr = oof(lambda: make_pipeline(ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), cat), ('n', StandardScaler(), num)]), LogisticRegression(max_iter=2000)), a[cat + num])
p_gbm = oof(gbm_make, a[F])
p_gbm_random = oof(gbm_make, a[F], list(KFold(5, shuffle=True, random_state=SEED).split(a)))
ids = pd.Series(np.arange(len(y))).groupby(g).apply(list).values
def boot(stat, n=1000):
    out = []
    for _ in range(n):
        idx = np.concatenate([ids[i] for i in rng.integers(0, len(ids), len(ids))]); out.append(stat(idx))
    return np.percentile(out, [2.5, 97.5]).round(3)
for name, p in [('logistic baseline', p_lr), ('GBM', p_gbm)]:
    print(f"{name}: AUC {roc_auc_score(y, p):.3f} CI95 {boot(lambda i: roc_auc_score(y[i], p[i]))}, PR-AUC {average_precision_score(y, p):.3f}, Brier {brier_score_loss(y, p):.4f}")
print('base rate', round(y.mean(), 3), '| GBM with random KFold (leaks rescuers):', round(roc_auc_score(y, p_gbm_random), 3))
top = p_gbm >= np.quantile(p_gbm, 0.8)
print('long-stay rate top 20% risk:', round(y[top].mean(), 3), boot(lambda i: y[i][top[i]].mean()), '| rest:', round(y[~top].mean(), 3))""")
md("""## 2b. Photo features (idea from past PetFinder.my winners)
The 2019 Adoption Prediction 2nd-place team used CNN features of each pet's first photo, and the 2021 Pawpularity winner used pretrained ImageNet features. We test the same idea with MobileNetV2, small enough to run in the visitor's browser. Images are decoded with PIL and resized with a hand-written bilinear resize that `app/photo.js` reproduces exactly. PCA (16 components) is fit inside each training fold. Needs Internet on (Keras downloads the ImageNet weights) and takes about 10 minutes on CPU.""")
code("""import tensorflow as tf
from PIL import Image
from sklearn.decomposition import PCA
IMG = next((d for d in sorted(glob.glob('/kaggle/input/**/train_images', recursive=True)) + ['../img1', 'img1'] if os.path.isdir(d)), None)
def bil(x, O=224):
    H, W, _ = x.shape; x = x.astype(np.float64)
    iy = (np.arange(O) + 0.5) * H / O - 0.5; fy = np.floor(iy).astype(int); y0 = np.clip(fy, 0, H - 1); y1 = np.clip(fy + 1, 0, H - 1); wy = (iy - fy)[:, None, None]
    ix = (np.arange(O) + 0.5) * W / O - 0.5; fx = np.floor(ix).astype(int); x0 = np.clip(fx, 0, W - 1); x1 = np.clip(fx + 1, 0, W - 1); wx = (ix - fx)[None, :, None]
    top = x[y0][:, x0] + (x[y0][:, x1] - x[y0][:, x0]) * wx; bot = x[y1][:, x0] + (x[y1][:, x1] - x[y1][:, x0]) * wx
    return (top + (bot - top) * wy) / 127.5 - 1
paths = [os.path.join(IMG, f'{pid}-1.jpg') for pid in a.PetID]; has = np.array([os.path.exists(q) for q in paths])
net = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(224, 224, 3))
E = np.zeros((len(a), 1280), np.float32); idx = np.where(has)[0]
for i in range(0, len(idx), 64):
    j = idx[i:i + 64]; E[j] = net.predict(np.stack([bil(np.asarray(Image.open(paths[k]).convert('RGB'))) for k in j]).astype(np.float32), verbose=0)
print('photos found:', int(has.sum()), 'of', len(a))
def oof_photo(k=16):
    o = np.zeros(len(y)); X0 = a[F].astype(float).values
    for tr, va in folds:
        pca = PCA(k, random_state=SEED).fit(E[tr][has[tr]])
        def tfm(ix):
            out = np.full((len(ix), k), np.nan); h = has[ix]; out[h] = pca.transform(E[ix][h]); return out
        o[va] = gbm_make().fit(np.hstack([X0[tr], tfm(tr)]), y[tr]).predict_proba(np.hstack([X0[va], tfm(va)]))[:, 1]
    return o
p_photo = oof_photo()
print(f"GBM + photo: AUC {roc_auc_score(y, p_photo):.3f} vs {roc_auc_score(y, p_gbm):.3f} without; change CI95 {boot(lambda i: roc_auc_score(y[i], p_photo[i]) - roc_auc_score(y[i], p_gbm[i]), 500)}")""")
md("### Duplicate photos\nThe same 2019 team found photos re-used across listings. A 64-bit difference hash (dHash) of the first photo finds them; the app computes the same hash in the browser.")
code("""def dhash(q):
    g = np.asarray(Image.open(q).convert('L').resize((9, 8), Image.LANCZOS), dtype=np.int16); return int(''.join('1' if b else '0' for b in (g[:, 1:] > g[:, :-1]).flatten()), 2)
H = pd.Series({pid: dhash(q) for pid, q, h in zip(a.PetID, paths, has) if h}); grp = H.groupby(H).groups
pairs = [(v[i], v[j]) for v in grp.values() if len(v) > 1 for i in range(len(v)) for j in range(i + 1, len(v))]
r = a.set_index('PetID').RescuerID
print('listing pairs sharing a first photo:', len(pairs), '| from different rescuer accounts:', sum(r[x] != r[y] for x, y in pairs))""")
md("## 3. Calibration and error analysis by rescuer type\nRescuer type is approximated here by how many listings a RescuerID has (1, 2 to 19, 20+). In production it is the account type PetFinder.my already knows. It is used for auditing and recalibration only, never as a model feature.")
code("""rc = a.RescuerID.map(a.RescuerID.value_counts()); a['rtype'] = np.where(rc == 1, 'individual', np.where(rc >= 20, 'large', 'small'))
a['y'] = y; a['p'] = p_gbm
print(a.groupby('rtype').agg(n=('y', 'size'), observed=('y', 'mean'), predicted=('p', 'mean')).round(3))
lp = np.log(np.clip(p_gbm, 1e-4, 1 - 1e-4) / (1 - np.clip(p_gbm, 1e-4, 1 - 1e-4)))
Z = np.column_stack([lp, a.rtype == 'individual', a.rtype == 'large']).astype(float); p_rec = np.zeros(len(y))
for tr, va in folds: p_rec[va] = LogisticRegression().fit(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
a['p1'] = p_rec
print('after cross-fitted recalibration: AUC', round(roc_auc_score(y, p_rec), 3)); print(a.groupby('rtype').p1.mean().round(3))""")
md("## 4. Sponsor match replay\nEach simulated month draws 1,250 listings with a care gap. A sponsor commits budget B. Policies fund whole asks until B runs out. Outcome proxy: share of match money reaching pets that were in fact not adopted within 100 days. This replays historical outcomes; it is not a live fundraising result.")
code("""m_all = a[a.ask > 0].reset_index(drop=True)
def fair_policy(m, B):
    w = (m.p1 * m.ask).groupby(m.rtype).sum(); w = w / w.sum(); f = []
    for t, s in w.items():
        o = m[m.rtype == t].sort_values('p1', ascending=False); f += list(o.index[o.ask.cumsum() <= B * s])
    left = B - m.loc[f, 'ask'].sum()
    for i in m.drop(index=f).sort_values('p1', ascending=False).index:
        if m.at[i, 'ask'] <= left: f.append(i); left -= m.at[i, 'ask']
    return m.loc[f]
def first_come(m, B):
    return m[m.ask.cumsum() <= B]
rows = []
for _ in range(200):
    m = m_all.sample(1250, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    need = m[m.y == 1].groupby('rtype').ask.sum(); need = need.get('individual', 0) / need.sum()
    for name, pol in [('first come', first_come), ('fair risk policy', fair_policy)]:
        f = pol(m, 10000); t = f.ask.sum()
        rows.append({'policy': name, 'to_long_stay': f[f.y == 1].ask.sum() / t, 'to_individual': f[f.rtype == 'individual'].ask.sum() / t,
                     'individual_need': need, 'held_escrow': f.escrow.sum() / t, 'budget_used': t / 10000})
r = pd.DataFrame(rows)
print(r.groupby('policy').agg(['mean', lambda s: s.quantile(0.025), lambda s: s.quantile(0.975)]).round(3).T)""")
md("## 5. Export for the browser app\nThe final model is trained on all rows and written to `model.json`. The app scores listings in the visitor's browser with a 40-line JavaScript tree walker (`app/model.js` in the repository), so there is no server or API cost.")
code("""final = gbm_make().fit(a[F], y)
trees = [{'f': n['feature_idx'].tolist(), 't': [float(x) for x in n['num_threshold']], 'l': n['left'].tolist(), 'r': n['right'].tolist(),
          'leaf': n['is_leaf'].astype(int).tolist(), 'v': [round(float(x), 6) for x in n['value']], 'mL': n['missing_go_to_left'].astype(int).tolist()}
         for n in (pr[0].nodes for pr in final._predictors)]
model = {'features': F, 'baseline': float(np.ravel(final._baseline_prediction)[0]), 'trees': trees}
json.dump(model, open('model.json', 'w'), separators=(',', ':')); print('trees', len(trees), 'KB', round(os.path.getsize('model.json') / 1024))
# Python re-implementation of the JS tree walk, as a parity check
def walk(t, x):
    i = 0
    while not t['leaf'][i]:
        v = x[t['f'][i]]; i = t['l'][i] if (t['mL'][i] if np.isnan(v) else v <= t['t'][i]) else t['r'][i]
    return t['v'][i]
X = a[F].astype(float).values[:300]
mine = 1 / (1 + np.exp(-(model['baseline'] + np.array([[walk(t, x) for t in trees] for x in X]).sum(1))))
print('max abs difference vs scikit-learn:', float(np.abs(mine - final.predict_proba(a[F].iloc[:300])[:, 1]).max()))""")
md("""## Limitations
- Listings are from 2018 to 2019; adoption patterns and prices may have changed.
- Prices come from SPCA Selangor's 2022 list; private clinics cost more (see data/vet_prices.csv in the repository).
- Rescuer type is approximated by listing counts here.
- The match replay uses historical adoption outcomes as a proxy for need; it does not estimate how many more donations a match brings in.
- Observational data: nothing here shows that funding care makes adoption faster.""")
nb['cells']=C; nbf.write(nb,'notebooks/caregap_analysis.ipynb')
