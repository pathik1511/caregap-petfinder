// Browser vs Python parity for the photo-aware long-stay model, on 300 training listings with photos.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  const errs = []; p.on('pageerror', e => errs.push(e.message));
  await p.goto('http://localhost:8766/'); await p.waitForFunction(() => window.MODEL || document.querySelector('#askOut h3'));
  const r = await p.evaluate(async () => {
    const S = await (await fetch('parity.json')).json(); const M = await (await fetch('model_photo.json')).json();
    const dP = [], dI = [];
    for (let k = 0; k < S.pet.length; k++) {
      const img = await Photo.loadImage(`img/${S.pet[k]}-1.jpg`); const pcs = await Photo.embed(M, img);
      const x = S.Xtab[k].concat(pcs); const prob = LongStay.longStayRisk(M, x);
      window.__pcs = window.__pcs || []; window.__pcs.push(pcs); dP.push(Math.abs(prob - S.p[k])); dI.push(Math.max(...pcs.map((v, i) => Math.abs(v - S.img[k][i]))));
    }
    const q = (a, f) => { const s = [...a].sort((u, v) => u - v); return s[Math.floor(f * (s.length - 1))]; };
    return { pcs: window.__pcs, n: dP.length, prob_median: q(dP, .5), prob_p95: q(dP, .95), prob_max: Math.max(...dP), pc_median: q(dI, .5), pc_max: Math.max(...dI) };
  });
  const pcs = r.pcs; delete r.pcs; require('fs').writeFileSync(process.env.HOME + '/work/logs/parity_browser_pcs.json', JSON.stringify(pcs)); console.log(JSON.stringify(r), 'errors', JSON.stringify(errs)); require('fs').writeFileSync(process.env.HOME + '/work/logs/parity_photo_result.json', JSON.stringify(r)); await b.close();
})();
