"""BUILD step 1: long-stay risk model for ANG-05.
Target: long_stay = AdoptionSpeed == 4 (no adoption within 100 days of listing).
Validation: 5-fold GroupKFold by RescuerID (BAN-17). Seed 42. Features use only listing fields known at listing time.
RescuerID-derived counts are excluded because they are computed over all listings, including later ones.
"""
import json, sys, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score
SEED = 42
rng = np.random.default_rng(SEED)
a = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/adoption/train/train.csv')
a['desc_len'] = a.Description.fillna('').str.len()
a['desc_words'] = a.Description.fillna('').str.split().str.len()
a['name_missing'] = a.Name.isna().astype(int)
a['mixed_breed'] = ((a.Breed1 == 307) | (a.Breed2 > 0)).astype(int)
a['fee_free'] = (a.Fee == 0).astype(int)
y = (a.AdoptionSpeed == 4).astype(int).values
g = a.RescuerID.values
cat = ['Type', 'Gender', 'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State', 'Color1']
num = ['Age', 'Quantity', 'Fee', 'VideoAmt', 'PhotoAmt', 'desc_len', 'desc_words', 'name_missing', 'mixed_breed', 'fee_free']
gbm_feats = cat + num + ['Breed1', 'Breed2', 'Color2', 'Color3']
folds = list(GroupKFold(5).split(a, y, g))

def oof_pred(make, X):
    o = np.zeros(len(y))
    for tr, va in folds:
        o[va] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    return o

base = np.zeros(len(y))
for tr, va in folds: base[va] = y[tr].mean()
lr = oof_pred(lambda: make_pipeline(ColumnTransformer([
        ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), cat),
        ('n', StandardScaler(), num)]), LogisticRegression(max_iter=2000, C=0.5)), a[cat + num])
gbm = oof_pred(lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=SEED), a[gbm_feats])

def boot_auc(p, n=1000):
    """Cluster bootstrap over rescuers (resample RescuerIDs)."""
    ids = pd.Series(np.arange(len(y))).groupby(g).apply(list).values
    out = []
    for _ in range(n):
        idx = np.concatenate([ids[i] for i in rng.integers(0, len(ids), len(ids))])
        if y[idx].min() == y[idx].max(): continue
        out.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(out, [2.5, 97.5])

res = {}
for name, p in [('base_rate', base), ('logistic', lr), ('gbm', gbm)]:
    r = {'auc': roc_auc_score(y, p) if name != 'base_rate' else 0.5, 'pr_auc': average_precision_score(y, p),
         'brier': brier_score_loss(y, p)}
    if name != 'base_rate':
        r['auc_ci95'] = boot_auc(p).round(3).tolist()
        top = p >= np.quantile(p, 0.8)
        r['long_stay_rate_top20pct'] = y[top].mean(); r['long_stay_rate_bottom80pct'] = y[~top].mean()
    res[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
res['n'] = int(len(y)); res['positives'] = int(y.sum()); res['rescuers'] = int(len(set(g)))

# error analysis on GBM by segment
a['p'] = gbm; a['y'] = y
rc = a.RescuerID.map(a.RescuerID.value_counts())
a['rescuer_type'] = np.where(rc == 1, 'single-listing', np.where(rc >= 20, 'large (20+)', 'small (2-19)'))
a['age_band'] = pd.cut(a.Age, [-1, 3, 12, 60, 1000], labels=['0-3m', '4-12m', '1-5y', '5y+'])
seg = {}
for col in ['Type', 'rescuer_type', 'age_band']:
    for k, d in a.groupby(col, observed=True):
        seg[f'{col}={k}'] = {'n': int(len(d)), 'pos_rate': round(d.y.mean(), 3),
                             'auc': round(roc_auc_score(d.y, d.p), 3) if d.y.nunique() > 1 else None,
                             'mean_pred': round(d.p.mean(), 3)}
res['segments'] = seg
# calibration deciles
a['dec'] = pd.qcut(a.p, 10, labels=False)
res['calibration_deciles'] = a.groupby('dec').agg(pred=('p', 'mean'), obs=('y', 'mean')).round(3).values.tolist()
print(json.dumps(res, indent=1))
json.dump(res, open('logs/longstay_results.json', 'w'), indent=1)
