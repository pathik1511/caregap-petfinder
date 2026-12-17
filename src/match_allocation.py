"""BUILD step 2: sponsor match allocation simulation for ANG-05.
Setup (all assumptions, no revenue projection):
- A sponsor commits a fixed monthly match budget B (RM). Each month ~1,250 new listings arrive (14,993 / 12).
- Each listing's ask = care gap at SPCA Selangor prices (src/care_gap_pricing.py, NGO tier).
- Sterilisation for animals under 4 months is ESCROWED: pledged now, released when the animal is old enough (BAN-20).
- Policies fund whole asks in order until B runs out:
  random   : arrival order (status quo, first come first served)
  risk     : highest out-of-fold long-stay risk first (GBM, GroupKFold by rescuer; logs/oof_longstay_gbm.npy)
  risk_fair: budget split by rescuer type in proportion to each type's share of total ask that month, then risk order inside each type
- Rescuer type here = listing count per RescuerID in the starter data (proxy). In production it is the account type
  PetFinder.my already knows (individual vs shelter); it is NOT a model feature (BAN-19).
- Outcome proxy: share of match RM reaching animals that were in fact not adopted within 100 days (they stay in rescuer care longest).
200 simulated months per budget, seed 42.
"""
import json, numpy as np, pandas as pd
SEED=42; rng=np.random.default_rng(SEED)
a=pd.read_csv('data/adoption/train/train.csv'); p=np.load('logs/oof_longstay_gbm.npy')
a['p']=p; a['y']=(a.AdoptionSpeed==4).astype(int)
rc=a.RescuerID.map(a.RescuerID.value_counts())
a['rtype']=np.where(rc==1,'individual',np.where(rc>=20,'large','small'))
V,D,S={'any':50},5,{1:180,2:120}
vac=(a.Vaccinated!=1)*50; dew=(a.Dewormed!=1)*5; ster=(a.Sterilized!=1)*a.Type.map(S)
a['ask']=(vac+dew+ster)*a.Quantity
a['escrow']=np.where(a.Age<4, ster*a.Quantity, 0)
a=a[a.ask>0].reset_index(drop=True)
def run(m,B,policy):
    if policy=='random': order=[m.index.values]
    elif policy=='risk': order=[m.sort_values('p',ascending=False).index.values]
    if policy in ('random','risk'):
        cum=m.loc[order[0],'ask'].cumsum(); funded=order[0][cum.values<=B]
    else:
        funded=[]
        share=m.groupby('rtype').ask.sum()/m.ask.sum()
        for t,s in share.items():
            sub=m[m.rtype==t].sort_values('p',ascending=False); cum=sub.ask.cumsum()
            funded+=list(sub.index[cum.values<=B*s])
        funded=np.array(funded)
    f=m.loc[funded]; tot=f.ask.sum()
    ind_need=m[(m.y==1)].groupby('rtype').ask.sum(); ind_need=ind_need.get('individual',0)/m[m.y==1].ask.sum()
    return {'spent':tot,'animals_funded':int(f.Quantity.sum()),'share_rm_to_long_stay':f[f.y==1].ask.sum()/tot,
            'share_rm_to_individual':f[f.rtype=='individual'].ask.sum()/tot,'individual_share_of_long_stay_need':ind_need,
            'escrow_share':f.escrow.sum()/tot}
res={}
for B in [5000,10000,20000]:
    rows={k:[] for k in ['random','risk','risk_fair']}
    for _ in range(200):
        m=a.sample(1250, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        for k in rows: rows[k].append(run(m,B,k))
    res[f'B={B}']={k:{c:[round(float(np.mean([r[c] for r in v])),3)]+np.percentile([r[c] for r in v],[2.5,97.5]).round(3).tolist() for c in v[0]} for k,v in rows.items()}
res['note']='each metric: [mean, 2.5th pct, 97.5th pct] over 200 simulated months'
res['month_total_ask_rm_mean']=round(float(a.ask.sum()/len(a)*1250*len(a)/14993),0)
print(json.dumps(res,indent=1)); json.dump(res,open('logs/match_allocation.json','w'),indent=1)
