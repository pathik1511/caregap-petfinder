# Idea from the 2019 2nd-place team: the same photo re-appears across listings. Here: a 64-bit difference hash (dHash)
# of the first photo, as a second signal for CareGap's duplicate-ask check. dHash is ~20 lines of canvas code in a browser.
import os, numpy as np, pandas as pd, json, collections
from PIL import Image
D='/root/work/img1'
def dhash(p):
    im=Image.open(p).convert('L').resize((9,8),Image.LANCZOS); a=np.asarray(im,dtype=np.int16)
    return int(''.join('1' if b else '0' for b in (a[:,1:]>a[:,:-1]).flatten()),2)
files=sorted(os.listdir(D)); H={f.rsplit('-',1)[0]:dhash(os.path.join(D,f)) for f in files}
a=pd.read_csv('/root/work/data/adoption/train/train.csv').set_index('PetID')
groups=collections.defaultdict(list)
for pid,h in H.items(): groups[h].append(pid)
dup=[v for v in groups.values() if len(v)>1]
pairs=[(x,y) for v in dup for i,x in enumerate(v) for y in v[i+1:]]
same_res=np.mean([a.at[x,'RescuerID']==a.at[y,'RescuerID'] for x,y in pairs]) if pairs else None
same_type=np.mean([a.at[x,'Type']==a.at[y,'Type'] for x,y in pairs]) if pairs else None
# near-duplicates within Hamming distance <= 4 (bucket by first 16 bits to keep it fast)
hs=np.array(list(H.values()),dtype=np.uint64); keys=list(H.keys())
near=0; near_same=0
buckets=collections.defaultdict(list)
for i,h in enumerate(hs): buckets[int(h)>>48].append(i)
for b in buckets.values():
    for ii,i in enumerate(b):
        for j in b[ii+1:]:
            d=bin(int(hs[i])^int(hs[j])).count('1')
            if 0<d<=4: near+=1; near_same+= a.at[keys[i],'RescuerID']==a.at[keys[j],'RescuerID']
res={'photos':len(H),'exact_dup_groups':len(dup),'exact_dup_pairs':len(pairs),'pairs_same_rescuer':round(float(same_res),3) if pairs else None,
     'pairs_same_species':round(float(same_type),3) if pairs else None,'near_dup_pairs_hamming_1_4_same_bucket':near,'near_same_rescuer':int(near_same)}
print(res); json.dump(res,open('/root/work/logs/photo_dupes.json','w'),indent=1)
