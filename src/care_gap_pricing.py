"""BUILD step 1: priced care-gap asks for ANG-05.
Care fields: 1 = yes, 2 = no, 3 = not sure. 'not sure' is priced as a gap and flagged for a vet check.
Default tier: NGO prices (SPCA Selangor). Sensitivity: private-clinic low and high.
Vaccination is priced as ONE core shot (conservative; kittens and puppies usually need 2 to 3).
Quantity > 1 listings are priced per animal x Quantity.
"""
import sys, json, pandas as pd
a = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/adoption/train/train.csv')
P = {'ngo': {'vacc': 50, 'deworm': 5, 'ster_cat': 120, 'ster_dog': 180},
     'private_low': {'vacc': 40, 'deworm': 5, 'ster_cat': 120, 'ster_dog': 400},
     'private_high': {'vacc': 80, 'deworm': 5, 'ster_cat': 250, 'ster_dog': 1500}}
def ask(r, t):
    p = P[t]; s = 0
    if r.Vaccinated != 1: s += p['vacc']
    if r.Dewormed != 1: s += p['deworm']
    if r.Sterilized != 1: s += p['ster_dog'] if r.Type == 1 else p['ster_cat']
    return s * r.Quantity
out = {}
for t in P:
    a['ask_' + t] = a.apply(lambda r: ask(r, t), axis=1)
    s = a['ask_' + t]
    out[t] = {'total_rm': int(s.sum()), 'median_ask_rm_nonzero': float(s[s > 0].median()), 'share_with_ask': round((s > 0).mean(), 3)}
a['not_sure_any'] = ((a.Vaccinated == 3) | (a.Dewormed == 3) | (a.Sterilized == 3))
out['share_needing_vet_check'] = round(a.not_sure_any.mean(), 3)
out['n_listings'] = len(a); out['n_animals'] = int(a.Quantity.sum())
# young animals cannot be sterilised yet: flag share under 4 months (assumption, typical vet guidance)
out['share_age_under_4m_with_ster_gap'] = round(((a.Age < 4) & (a.Sterilized != 1)).mean(), 3)
print(json.dumps(out, indent=1)); json.dump(out, open('logs/care_gap_results.json', 'w'), indent=1)
