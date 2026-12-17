// In-browser long-stay scorer. Pure JS, no dependencies, no network calls after model.json loads.
// Mirrors scikit-learn HistGradientBoostingClassifier prediction (raw sum of tree leaf values + baseline, then sigmoid).
(function (root) {
  function treeValue(t, x) {
    let i = 0;
    while (!t.leaf[i]) {
      const v = x[t.f[i]];
      const goLeft = (v === null || Number.isNaN(v)) ? t.mL[i] === 1 : v <= t.t[i];
      i = goLeft ? t.l[i] : t.r[i];
    }
    return t.v[i];
  }
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  function rawScore(model, x) { let s = model.baseline; for (const t of model.trees) s += treeValue(t, x); return s; }
  function longStayRisk(model, x) { return sigmoid(rawScore(model, x)); }
  // rescuerType: 'individual' | 'small' | 'large' (account type known to the platform)
  function recalibrated(model, p, rescuerType) {
    const r = model.recal, q = Math.min(Math.max(p, 1e-4), 1 - 1e-4);
    const z = r.intercept + r.coef_logit * Math.log(q / (1 - q)) + (rescuerType === 'individual' ? r.coef_individual : 0) + (rescuerType === 'large' ? r.coef_large : 0);
    return sigmoid(z);
  }
  // Feature vector from a listing object (same derivations as src/export_model.py)
  function featurize(model, L) {
    const desc = (L.Description || '').trim();
    const d = Object.assign({}, L, {
      desc_len: (L.Description || '').length, desc_words: desc ? desc.split(/\s+/).length : 0,
      name_missing: L.Name ? 0 : 1, mixed_breed: (L.Breed1 === 307 || (L.Breed2 || 0) > 0) ? 1 : 0, fee_free: (L.Fee || 0) === 0 ? 1 : 0
    });
    return model.features.map(f => (d[f] === undefined || d[f] === null ? (f.startsWith('img_') ? NaN : 0) : Number(d[f])));
  }
  const api = { longStayRisk, recalibrated, featurize, rawScore };
  if (typeof module !== 'undefined') module.exports = api; else root.LongStay = api;
})(this);
