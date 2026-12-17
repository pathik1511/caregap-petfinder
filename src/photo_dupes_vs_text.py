# How many photo-hash duplicate pairs does the text duplicate check (trigram Jaccard >= 0.55 behind the attribute gate) miss?
import os, numpy as np, pandas as pd, collections, json
from PIL import Image
D='/root/work/img1'
def dhash(p):
    im=Image.open(p).convert('L').resize((9,8),Image.LANCZOS); a=np.asarray(im,dtype=np.int16)
    return int(''.join('1' if b else '0' for b in (a[:,1:]>a[:,:-1]).flatten()),2)
H={f.rsplit('-',1)[0]:dhash(os.path.join(D,f)) for f in sorted(os.listdir(D))}
a=pd.read_csv('data/adoption/train/train.csv').set_index('PetID')
def grams(s):
    s=' '.join(str(s if isinstance(s,str) else '').lower().split()); return {s[i:i+3] for i in range(len(s)-2)}
def jac(A,B): n=len(A&B); return n/max(1,len(A)+len(B)-n)
g=collections.defaultdict(list)
for k,h in H.items(): g[h].append(k)
pairs=[(v[i],v[j]) for v in g.values() if len(v)>1 for i in range(len(v)) for j in range(i+1,len(v))]
rows=[]
for x,y in pairs:
    X,Y=a.loc[x],a.loc[y]
    gate=X.Type==Y.Type and X.Gender==Y.Gender and X.Color1==Y.Color1 and abs(X.Age-Y.Age)<=3
    j=jac(grams(X.Description),grams(Y.Description)); rows.append({'same_rescuer':X.RescuerID==Y.RescuerID,'gate':gate,'jac':j,'text_flag':gate and j>=0.55})
r=pd.DataFrame(rows)
res={'pairs':len(r),'text_check_catches':int(r.text_flag.sum()),'text_check_misses':int((~r.text_flag).sum()),
     'misses_cross_rescuer':int(((~r.text_flag)&(~r.same_rescuer)).sum()),'cross_rescuer_pairs':int((~r.same_rescuer).sum()),
     'gate_fails':int((~r.gate).sum())}
print(res); json.dump(res,open('logs/photo_dupes_vs_text.json','w'),indent=1)
