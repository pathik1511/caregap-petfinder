"""Safeguard: catch the same animal listed twice to collect two asks or two matches.
No labelled duplicates exist, so we plant them: copy 500 real listings and perturb them the way a re-lister would
(rename, reword or trim the description, shift age by 0 to 2 months, change photo count), then mix them into the 14,993
originals. The detector must find each planted copy's original and must not flag unrelated listings.
Detector: same Type, Gender, Color1 and |age gap| <= 3 months, then char 3-5gram TF-IDF cosine of the description.
Threshold chosen on one half of the planted set (seed 42) and reported on the other half. Seed 42.
"""
import json, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
SEED=42; rng=np.random.default_rng(SEED)
a=pd.read_csv('data/adoption/train/train.csv'); a=a[a.Description.fillna('').str.len()>=40].reset_index(drop=True)
src=a.sample(500,random_state=SEED).reset_index(drop=True)
def perturb(r):
    w=str(r.Description).split(); k=rng.integers(0,4)
    if k==0: w=w[int(len(w)*0.2):]                          # trim the opening
    elif k==1: w=[x for x in w if rng.random()>0.15]          # drop 15% of words
    elif k==2: rng.shuffle(sents:=re.split(r'(?<=[.!?])\s+',' '.join(w))); w=' '.join(sents).split()
    else: w=w+['Please','contact','me','for','more','details.']
    r=r.copy(); r.Description=' '.join(w); r.Name='Baby'+str(rng.integers(100)); r.Age=max(0,r.Age+int(rng.integers(0,3)))
    r.PhotoAmt=max(0,r.PhotoAmt+int(rng.integers(-2,3))); return r
dups=pd.DataFrame([perturb(r) for _,r in src.iterrows()]); dups['orig_pid']=src.PetID.values
allx=pd.concat([a.assign(orig_pid=None),dups],ignore_index=True)
vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True).fit(allx.Description.fillna(''))
Xo=vec.transform(a.Description.fillna('')); Xd=vec.transform(dups.Description)
def best_match(row_vec, r, exclude_pid=None):
    cand=a[(a.Type==r.Type)&(a.Gender==r.Gender)&(a.Color1==r.Color1)&((a.Age-r.Age).abs()<=3)]
    if exclude_pid is not None: cand=cand[cand.PetID!=exclude_pid]
    if not len(cand): return None,0.0
    s=cosine_similarity(row_vec,Xo[cand.index]).ravel(); j=s.argmax(); return cand.PetID.iloc[j],float(s[j])
# planted copies: score of their best match
pos=[best_match(Xd[i],dups.iloc[i]) for i in range(len(dups))]
pos_score=np.array([s for _,s in pos]); pos_hit=np.array([p==o for (p,_),o in zip(pos,dups.orig_pid)])
# negatives: 2,000 originals matched against all OTHER originals (their own row excluded)
neg_idx=rng.choice(len(a),2000,replace=False)
neg_score=np.array([best_match(Xo[i],a.iloc[i],exclude_pid=a.PetID.iloc[i])[1] for i in neg_idx])
half=np.arange(500)<250
best=max(np.arange(0.30,0.96,0.01),key=lambda th:((pos_score[half]>=th)&pos_hit[half]).mean()-(neg_score[:1000]>=th).mean())
rec=((pos_score[~half]>=best)&pos_hit[~half]).mean(); fpr=(neg_score[1000:]>=best).mean()
out={'threshold':round(float(best),2),'recall_heldout_planted':round(float(rec),3),'n_planted_heldout':int((~half).sum()),
     'false_flag_rate_heldout_originals':round(float(fpr),4),'n_originals_heldout':1000,
     'note':'Real near-duplicates may exist among originals (rescuers do repost), so the false-flag rate is an upper bound.'}
print(json.dumps(out,indent=1)); json.dump(out,open('logs/duplicate_detector.json','w'),indent=1)

# Who are the flagged originals matched to? Same rescuer suggests a real repost or a shelter template, not a random collision.
held=neg_idx[1000:]; flagged=[i for i,s in zip(held,neg_score[1000:]) if s>=best]
same=0
for i in flagged:
    pid,_=best_match(Xo[i],a.iloc[i],exclude_pid=a.PetID.iloc[i]); same+=int(a.loc[a.PetID==pid,'RescuerID'].iloc[0]==a.RescuerID.iloc[i])
out['flagged_originals']=len(flagged); out['flagged_matched_to_same_rescuer']=same
print('flagged',len(flagged),'same rescuer',same); json.dump(out,open('logs/duplicate_detector.json','w'),indent=1)
