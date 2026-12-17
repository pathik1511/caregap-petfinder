// CareGap demo app. All scoring is client-side (model.js + model.json). Payments are simulated.
const PRICES = { vacc: 50, deworm: 5, ster: { 1: 180, 2: 120 } }; // SPCA Selangor clinic list (2022), data/vet_prices.csv
const MIN_STER_AGE = 4; // months; under this, sterilisation money is held
const MATCH_CAP = 1.0;  // sponsor matches donations 1:1 up to the ask
let MODEL = null, MODEL_P = null; // listing-only model; photo model (loaded when a photo is added)
const $ = s => document.querySelector(s);
const rm = x => 'RM' + Math.round(x).toLocaleString('en-MY');

function priceAsk(L) {
  const q = Math.max(1, Number(L.Quantity) || 1), lines = [];
  if (Number(L.Vaccinated) !== 1) lines.push({ item: 'Core vaccination' + (Number(L.Vaccinated) === 3 ? ' (status not sure: vet check first)' : ''), rm: PRICES.vacc * q, hold: false });
  if (Number(L.Dewormed) !== 1) lines.push({ item: 'Deworming', rm: PRICES.deworm * q, hold: false });
  if (Number(L.Sterilized) !== 1) {
    const young = Number(L.Age) < MIN_STER_AGE;
    lines.push({ item: (Number(L.Type) === 1 ? 'Dog' : 'Cat') + ' sterilisation' + (young ? ' (held until 4 months old)' : ''), rm: PRICES.ster[Number(L.Type)] * q, hold: young });
  }
  const total = lines.reduce((s, l) => s + l.rm, 0), held = lines.filter(l => l.hold).reduce((s, l) => s + l.rm, 0);
  return { lines, total, held, payableNow: total - held, q };
}
function risk(L) {
  // With a photo, use the photo model; without one, the listing-only model. (A missing photo in training data means a listing
  // with no photos at all, which waits longer, so scoring a photo-less form with the photo model would overstate risk.)
  const M = (MODEL_P && L.img_pc1 !== undefined) ? MODEL_P : MODEL;
  const x = LongStay.featurize(M, L), p = LongStay.longStayRisk(M, x);
  return LongStay.recalibrated(M, p, L.rtype || 'individual');
}
function riskWords(p) { return p >= 0.45 ? 'High' : p >= 0.25 ? 'Medium' : 'Low'; }

// ---------- 1. Rescuer
const PHOTO = { pcs: null, hash: null, url: null };
async function onPhoto(file) {
  const out = $('#photoOut'); if (!file) return;
  if (PHOTO.url) URL.revokeObjectURL(PHOTO.url);
  PHOTO.url = URL.createObjectURL(file); out.innerHTML = '<p class="sim">Reading the photo on this device (first time loads a 20 MB model)...</p>';
  try {
    const img = await Photo.loadImage(PHOTO.url); PHOTO.hash = Photo.dhash(img);
    MODEL_P = MODEL_P || await (await fetch('model_photo.json')).json(); PHOTO.pcs = await Photo.embed(MODEL_P, img);
    out.innerHTML = `<img class="thumb" src="${PHOTO.url}" alt="Pet photo preview"><span class="sim"> Photo read. It never leaves this device.</span>`;
  } catch (e) { console.error('photo', e); PHOTO.pcs = null; out.innerHTML = '<p class="sim">Could not read this photo. The estimate uses the listing fields only.</p>'; }
  renderAsk();
}
function readForm() {
  const f = new FormData($('#listing')), L = {};
  for (const [k, v] of f.entries()) L[k] = (k === 'Name' || k === 'Description' || k === 'rtype') ? v : Number(v);
  L.Breed2 = 0; L.Color1 = 1; L.Color2 = 0; L.Color3 = 0;
  if (PHOTO.pcs) PHOTO.pcs.forEach((v, i) => { L['img_pc' + (i + 1)] = v; });
  L.photoHash = PHOTO.hash;
  return L;
}
function renderAsk() {
  const L = readForm(), a = priceAsk(L), p = risk(L);
  const name = (L.Name || 'This pet').replace(/[<>&]/g, '');
  if (!a.total) { $('#askOut').innerHTML = `<p><b>${name}</b> has no open care items. Nothing to fund here, which is great news.</p>`; return; }
  $('#askOut').innerHTML = `
    <h3>${name}'s care ask: ${rm(a.total)}</h3>
    <table><tr><th>Item</th><th>Cost</th></tr>${a.lines.map(l => `<tr><td>${l.item}${l.hold ? ' <span class="badge hold">held</span>' : ''}</td><td>${rm(l.rm)}</td></tr>`).join('')}</table>
    <p>${a.held ? `${rm(a.held)} is held until ${name} is old enough to be sterilised. ` : ''}Payable to the partner clinic now: <b>${rm(a.payableNow)}</b>.</p>
    <p>Chance ${name} is still waiting after 100 days: <span class="risk">${Math.round(p * 100)}%</span> (${riskWords(p)}). ${p >= 0.35 ? 'This ask is likely to get sponsor match priority.' : 'Sponsor match goes first to pets who are likely to wait longer.'}</p>
    <p class="sim">${PHOTO.pcs ? 'Includes the photo, read on this device.' : 'Add a photo to include it in the estimate.'}</p>
    <p class="sim">Estimate from a model trained on 2018-2019 PetFinder.my listings; validated AUC 0.746 on rescuers it never saw. It is a ranking aid, not a promise.</p>`;
}

// ---------- synthetic demo animals (invented; no competition rows are shown)
const DESCS = ['Rescued from a drain after heavy rain, shy at first but loves chin scratches.',
 'Senior girl who guarded a construction site for years. Calm, good with kids.',
 'Litter of five found in a shoebox outside a mamak stall. Eating wet food now.',
 'Playful young boy, walks well on a leash and knows sit.',
 'Ginger tom with one torn ear, very vocal at dinner time, litter trained.',
 'Three puppies from a factory compound, mother is being sterilised too.',
 'Tiny tabby with an eye infection that is now treated. Needs a quiet home.',
 'Old gentle dog, slow on walks, sleeps most of the day by the door.',
 'Calico who follows people around the condo lobby asking for attention.',
 'Energetic black puppy, chews everything, would suit an active family.',
 'Newborn kittens bottle fed by the rescuer every three hours.',
 'Shy black dog found on the highway shoulder, slowly learning to trust.'];
const DEMO = [
  ['Milo', 2, 8, 1, 2, 2, 2, 'individual', 3], ['Bunga', 1, 30, 1, 2, 1, 2, 'individual', 2], ['Tompok', 2, 2, 3, 2, 2, 2, 'large', 5],
  ['Coco', 1, 14, 1, 1, 1, 2, 'small', 4], ['Oyen', 2, 36, 1, 1, 2, 2, 'individual', 1], ['Labu', 1, 3, 2, 2, 2, 2, 'large', 6],
  ['Si Comel', 2, 5, 1, 3, 3, 3, 'small', 2], ['Bobby', 1, 60, 1, 1, 1, 2, 'individual', 1], ['Kiki', 2, 12, 1, 2, 1, 2, 'small', 3],
  ['Rocky', 1, 7, 1, 2, 2, 2, 'large', 8], ['Mimi', 2, 1, 4, 2, 2, 2, 'individual', 2], ['Hitam', 1, 24, 1, 2, 2, 2, 'individual', 1]
].map(([Name, Type, Age, Quantity, Vaccinated, Dewormed, Sterilized, rtype, PhotoAmt], i) => ({
  id: i, Name, Type, Age, Quantity, Vaccinated, Dewormed, Sterilized, rtype, PhotoAmt, Gender: 1 + (i % 2), MaturitySize: 2, FurLength: 1,
  Health: 1, Fee: 0, State: 41326, VideoAmt: 0, Breed1: Type === 1 ? 307 : 266, Breed2: 0, Color1: 1 + (i % 7), Color2: 0, Color3: 0,
  Description: DESCS[i], raised: 0
}));

// ---------- 3. Sponsor allocation (mirrors src/match_policy.py)
function allocate(items, B) {
  const need = {}; items.forEach(it => need[it.rtype] = (need[it.rtype] || 0) + it.p * it.ask.payableNow);
  const tot = Object.values(need).reduce((a, b) => a + b, 0) || 1, funded = new Set();
  for (const t of Object.keys(need)) {
    let cap = B * need[t] / tot, used = 0;
    items.filter(i => i.rtype === t).sort((a, b) => b.p - a.p).forEach(i => { if (used + i.ask.payableNow <= cap) { used += i.ask.payableNow; funded.add(i.id); } });
  }
  let left = B - items.filter(i => funded.has(i.id)).reduce((s, i) => s + i.ask.payableNow, 0);
  items.filter(i => !funded.has(i.id)).sort((a, b) => b.p - a.p).forEach(i => { if (i.ask.payableNow <= left) { left -= i.ask.payableNow; funded.add(i.id); } });
  return funded;
}
let ITEMS = [], MATCHED = new Set(); const GIFTS = [], DONE = new Set();
function scoreDemo() {
  ITEMS = DEMO.map(d => Object.assign(d, { ask: priceAsk(d), p: risk(d) })).filter(d => d.ask.total > 0);
  MATCHED = allocate(ITEMS, Number($('#budget').value) / 2); // half the budget is reserved per half-month cycle in the demo
}
function renderSponsor() {
  const B = Number($('#budget').value); $('#budgetVal').textContent = rm(B);
  const f = allocate(ITEMS, B), fi = ITEMS.filter(i => f.has(i.id)), spent = fi.reduce((s, i) => s + i.ask.payableNow, 0);
  const by = t => fi.filter(i => i.rtype === t).reduce((s, i) => s + i.ask.payableNow, 0);
  const label = { individual: 'Individual rescuers', small: 'Small groups', large: 'Shelters' };
  $('#sponsorOut').innerHTML = `
    <div class="card"><p>This month's budget funds <b>${fi.length}</b> of ${ITEMS.length} asks (${rm(spent)} of ${rm(B)}).</p>
    ${['individual', 'small', 'large'].map(t => `<p>${label[t]}: ${rm(by(t))}</p><div class="barwrap"><div class="bar" style="width:${spent ? 100 * by(t) / spent : 0}%"></div></div>`).join('')}
    <table><tr><th>Pet</th><th>Rescuer</th><th>Payable now</th><th>Long-stay risk</th><th>Matched</th></tr>
    ${ITEMS.slice().sort((a, b) => b.p - a.p).map(i => `<tr><td>${i.Name}</td><td>${label[i.rtype]}</td><td>${rm(i.ask.payableNow)}</td><td>${Math.round(i.p * 100)}%</td><td>${f.has(i.id) ? 'Yes' : 'No'}</td></tr>`).join('')}</table>
    <p class="sim">In a replay of 200 months of starter listings with RM10,000 a month, this policy sent 75% of match money to pets that waited 100+ days, against 28% for first come, first served.</p></div>`;
}

// ---------- 2. Donor
function renderPets() {
  $('#pets').innerHTML = ITEMS.slice().sort((a, b) => b.p - a.p).map(i => `
    <div class="card pet"><h3>${i.Name}</h3>
      <p>${i.Type === 1 ? 'Dog' : 'Cat'}, ${i.Age} months${i.Quantity > 1 ? `, litter of ${i.Quantity}` : ''}</p>
      ${MATCHED.has(i.id) ? '<span class="badge">1:1 sponsor match</span>' : ''}${i.ask.held ? '<span class="badge hold">part held until 4 months</span>' : ''}
      <p>${i.ask.lines.map(l => l.item.replace(/ \(.*\)/, '')).join(', ')}</p>
      <p><b>${rm(i.raised)}</b> raised of ${rm(i.ask.total)}</p>
      <div class="barwrap"><div class="bar" style="width:${Math.min(100, 100 * i.raised / i.ask.total)}%"></div></div>
      <p><button class="primary" data-give="${i.id}">Give ${rm(Math.min(50, i.ask.total - i.raised) || 0)}</button></p></div>`).join('');
}
function give(id) {
  const i = ITEMS.find(x => x.id === id), amt = Math.min(50, i.ask.total - i.raised);
  if (amt <= 0) return;
  if (!velocityOk()) { $('#checkout').classList.remove('hidden'); $('#checkout').innerHTML = '<b>Slow down.</b> More than 5 gifts in a minute from one browser is paused for a minute. This stops scripted gifts from cycling the sponsor match.'; return; }
  const match = MATCHED.has(id) ? Math.min(amt * MATCH_CAP, i.ask.total - i.raised - amt) : 0;
  i.raised += amt + match;
  GIFTS.push({ pet: i.Name, id: i.id, amt, match, at: new Date().toLocaleString('en-MY') });
  $('#checkout').classList.remove('hidden');
  $('#checkout').innerHTML = `<h3>Simulated checkout complete</h3><p>You gave ${rm(amt)} for ${i.Name}${match ? `, and the sponsor matched ${rm(match)}` : ''}.
    The money is paid to the partner clinic against: ${i.ask.lines.map(l => l.item.replace(/ \(.*\)/, '')).join(', ')}.</p>
    <p class="sim">No real payment was taken. In production this step is a Stripe Checkout (or DuitNow QR) session paid out to the clinic.</p>`;
  renderPets();
}

// ---------- 4. Clinic confirmation and donor receipt
function renderClinic() {
  const funded = ITEMS.filter(i => i.raised > 0);
  if (!funded.length) { $('#clinicOut').innerHTML = '<div class="card">No funded asks yet. Give to a pet on the Donor tab, then come back here.</div>'; return; }
  $('#clinicOut').innerHTML = funded.map(i => `<div class="card"><h3>${i.Name}: ${rm(i.raised)} raised of ${rm(i.ask.total)}</h3>
    <table><tr><th>Line item</th><th>Price</th><th>Status</th></tr>${i.ask.lines.map((l, k) => {
      const key = i.id + ':' + k, done = DONE.has(key), covered = i.ask.lines.slice(0, k + 1).reduce((s, x) => s + x.rm, 0) <= i.raised;
      const status = done ? 'Done, funds released' : l.hold ? 'Held until 4 months old' : covered ? `<button class="primary" data-done="${key}">Mark done</button>` : 'Waiting for funds';
      return `<tr><td>${l.item.replace(/ \(.*\)/, '')}</td><td>${rm(l.rm)}</td><td>${status}</td></tr>`; }).join('')}</table></div>`).join('');
}
function markDone(key) {
  DONE.add(key); const [id, k] = key.split(':').map(Number), i = ITEMS.find(x => x.id === id), l = i.ask.lines[k];
  const gifts = GIFTS.filter(g => g.id === id);
  $('#receipt').classList.remove('hidden');
  $('#receipt').innerHTML = `<h3>Receipt sent to ${gifts.length} donor${gifts.length === 1 ? '' : 's'}</h3>
    <p>${l.item.replace(/ \(.*\)/, '')} for ${i.Name} was completed at the partner clinic on ${new Date().toLocaleDateString('en-MY')}. ${rm(l.rm)} was released to the clinic.</p>
    <p>Gifts that paid for it: ${gifts.map(g => `${rm(g.amt)}${g.match ? ` + ${rm(g.match)} sponsor match` : ''} (${g.at})`).join('; ')}.</p>
    <p class="sim">Simulated clinic and receipt. In production the clinic confirms from its own login, and the donor gets this by email.</p>`;
  renderClinic();
}

// ---------- safeguards
// 1) Duplicate-ask check: same species, gender, colour and age within 3 months, then character-trigram Jaccard >= 0.55.
//    Validated on 500 planted re-listings (src/duplicate_detector_light.py): 99.2% caught, 12.1% of genuine listings
//    flagged (almost all match the same rescuer's other listing). A flag sends the ask to review; it never blocks.
const grams = s => { s = String(s || '').toLowerCase().replace(/\s+/g, ' '); const g = new Set(); for (let i = 0; i < s.length - 2; i++) g.add(s.slice(i, i + 3)); return g; };
const jaccard = (A, B) => { let n = 0; A.forEach(x => { if (B.has(x)) n++; }); return n / Math.max(1, A.size + B.size - n); };
let REGISTRY = null;
function dupCheck(L) {
  REGISTRY = REGISTRY || DEMO.map(d => ({ name: d.Name, Type: d.Type, Gender: d.Gender, Color1: d.Color1, Age: d.Age, g: grams(d.Description), h: null }));
  if (L.photoHash) { const hit = REGISTRY.find(r => r.h && Photo.hamming(r.h, L.photoHash) <= 6); if (hit) return { s: 1, name: hit.name, photo: true }; }
  const g = grams(L.Description); let best = { s: 0 };
  REGISTRY.filter(r => r.Type === L.Type && r.Gender === L.Gender && r.Color1 === L.Color1 && Math.abs(r.Age - L.Age) <= 3)
    .forEach(r => { const s = jaccard(g, r.g); if (s > best.s) best = { s, name: r.name }; });
  return best;
}
function submitAsk() {
  const L = readForm(), d = dupCheck(L), a = priceAsk(L), name = (L.Name || 'This pet').replace(/[<>&]/g, '');
  const box = $('#submitOut');
  if (!a.total) { box.textContent = 'Nothing to submit: no open care items.'; return; }
  if (d.photo) box.innerHTML = `<b>Held for review.</b> This photo matches the one on the ask for ${d.name} already listed, even though the name and text differ. A volunteer checks it before it can receive donations or match money.`;
  else if (d.s >= 0.55) box.innerHTML = `<b>Held for review.</b> This looks like the ask for ${d.name} already listed (text ${Math.round(d.s * 100)}% similar, same species, gender, colour and age). A volunteer checks it before it can receive donations or match money.`;
  else { REGISTRY.push({ name, Type: L.Type, Gender: L.Gender, Color1: L.Color1, Age: L.Age, g: grams(L.Description), h: L.photoHash || null });
    box.innerHTML = `<b>Submitted.</b> ${name}'s ask is live. The partner clinic confirms the line items before any money is paid out. Submit the same pet again to see the duplicate check.`; }
}
// 2) Velocity limit: at most 5 gifts per minute from one browser (demo of the server-side rule).
const GIFT_TIMES = [];
function velocityOk() { const now = Date.now(); while (GIFT_TIMES.length && now - GIFT_TIMES[0] > 60000) GIFT_TIMES.shift(); if (GIFT_TIMES.length >= 5) return false; GIFT_TIMES.push(now); return true; }

// ---------- wiring
document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button, .tab').forEach(e => e.classList.remove('on'));
  b.classList.add('on'); $('#' + b.dataset.tab).classList.add('on'); if (b.dataset.tab === 'clinic') renderClinic();
});
$('#listing').addEventListener('input', renderAsk);
$('#submitAsk').addEventListener('click', submitAsk);
$('#photoIn').addEventListener('change', e => onPhoto(e.target.files[0]));
$('#clinicOut').addEventListener('click', e => { const b = e.target.closest('[data-done]'); if (b) markDone(b.dataset.done); });
$('#budget').addEventListener('input', renderSponsor);
$('#pets').addEventListener('click', e => { const b = e.target.closest('[data-give]'); if (b) give(Number(b.dataset.give)); });
fetch('model.json').then(r => r.json()).then(m => { MODEL = m; renderAsk(); scoreDemo(); renderPets(); renderSponsor(); })
  .catch(() => { $('#askOut').textContent = 'Could not load the model file. Open this page through a web server (for example: python -m http.server).'; });
