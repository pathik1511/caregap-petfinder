"""Browser variant of the duplicate check: character-trigram Jaccard (no TF-IDF), same attribute gate.
Same planted-duplicate protocol and seed as src/duplicate_detector.py (it imports that file's setup)."""
import json, numpy as np, re, importlib.util, sys
spec=importlib.util.spec_from_file_location('d','src/duplicate_detector.py')
# reuse planted data by re-running only the setup part
src_code=open('src/duplicate_detector.py').read().split('vec=TfidfVectorizer')[0]
ns={}; exec(src_code,ns); a,dups,rng=ns['a'],ns['dups'],np.random.default_rng(42)
def grams(s): s=re.sub(r'\s+',' ',str(s).lower()); return {s[i:i+3] for i in range(len(s)-2)}
G=[grams(x) for x in a.Description]
def best(desc,r,excl=None):
    g=grams(desc); m=(a.Type==r.Type)&(a.Gender==r.Gender)&(a.Color1==r.Color1)&((a.Age-r.Age).abs()<=3)
    if excl is not None: m&=a.PetID!=excl
    bs,bp=0.0,None
    for i in np.flatnonzero(m.values):
        j=len(g&G[i])/max(1,len(g|G[i]))
        if j>bs: bs,bp=j,a.PetID.iloc[i]
    return bp,bs
pos=[best(dups.Description.iloc[i],dups.iloc[i]) for i in range(len(dups))]
ps=np.array([s for _,s in pos]); hit=np.array([p==o for (p,_),o in zip(pos,dups.orig_pid)])
neg_idx=rng.choice(len(a),2000,replace=False); ns_=np.array([best(a.Description.iloc[i],a.iloc[i],a.PetID.iloc[i])[1] for i in neg_idx])
half=np.arange(500)<250
th=max(np.arange(0.2,0.95,0.01),key=lambda t:((ps[half]>=t)&hit[half]).mean()-(ns_[:1000]>=t).mean())
out={'threshold':round(float(th),2),'recall_heldout_planted':round(float(((ps[~half]>=th)&hit[~half]).mean()),3),'false_flag_rate_heldout_originals':round(float((ns_[1000:]>=th).mean()),4)}
print(json.dumps(out)); json.dump(out,open('logs/duplicate_detector_light.json','w'))
