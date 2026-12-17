"""Final match policy (RES-20) with leftover pass. Seed 42.
Pass 1: split budget B by rescuer type in proportion to predicted long-stay need (sum p_recal * ask); fund whole asks in
        recalibrated-risk order inside each type.
Pass 2: spend what is left on unfunded asks in global recalibrated-risk order, skipping asks that no longer fit.
"""
import json, numpy as np, pandas as pd
def allocate(m, B, pcol='p1'):
    w=(m[pcol]*m.ask).groupby(m.rtype).sum(); w=w/w.sum(); funded=[]
    for t,s in w.items():
        o=m[m.rtype==t].sort_values(pcol,ascending=False); funded+=list(o.index[o.ask.cumsum()<=B*s])
    left=B-m.loc[funded,'ask'].sum()
    for i in m.drop(index=funded).sort_values(pcol,ascending=False).index:
        if m.at[i,'ask']<=left: funded.append(i); left-=m.at[i,'ask']
    return m.loc[funded]
if __name__=='__main__':
    SEED=42; rng=np.random.default_rng(SEED)
    a=pd.read_csv('data/adoption/train/train.csv'); a['p1']=np.load('logs/oof_longstay_recal.npy')
    a['y']=(a.AdoptionSpeed==4).astype(int); rc=a.RescuerID.map(a.RescuerID.value_counts())
    a['rtype']=np.where(rc==1,'individual',np.where(rc>=20,'large','small'))
    ster=(a.Sterilized!=1)*a.Type.map({1:180,2:120})
    a['ask']=((a.Vaccinated!=1)*50+(a.Dewormed!=1)*5+ster)*a.Quantity; a['escrow']=np.where(a.Age<4,ster*a.Quantity,0)
    a=a[a.ask>0].reset_index(drop=True); out={}
    for B in [5000,10000,20000]:
        r=[]
        for _ in range(200):
            m=a.sample(1250,random_state=int(rng.integers(1e9))).reset_index(drop=True); f=allocate(m,B); t=f.ask.sum()
            need=m[m.y==1].groupby('rtype').ask.sum(); need=need.get('individual',0)/need.sum()
            r.append([t/B, f[f.y==1].ask.sum()/t, f[f.rtype=='individual'].ask.sum()/t, need, f.escrow.sum()/t, f.Quantity.sum()])
        r=np.array(r); out[f'B={B}']={n:[round(float(r[:,i].mean()),3)]+np.percentile(r[:,i],[2.5,97.5]).round(3).tolist()
            for i,n in enumerate(['budget_used','share_rm_to_long_stay','share_rm_to_individual','individual_share_of_long_stay_need','escrow_share','animals_funded'])}
    print(json.dumps(out,indent=1)); json.dump(out,open('logs/match_policy_final.json','w'),indent=1)
