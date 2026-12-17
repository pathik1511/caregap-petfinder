// End-to-end: photo upload -> on-device embedding -> risk update; same photo under a new name and text -> held for review.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1280, height: 900 } });
  const errs = []; p.on('pageerror', e => errs.push(e.message)); p.on('console', m => m.type() === 'error' && errs.push(m.text()));
  await p.goto('http://localhost:8766/'); await p.waitForSelector('#askOut h3');
  const before = await p.textContent('#askOut .risk');
  const photo = process.argv[2]; const t0 = Date.now();
  await p.setInputFiles('#photoIn', photo); await p.waitForSelector('#photoOut img.thumb', { timeout: 60000 });
  const after = await p.textContent('#askOut .risk'), note = await p.textContent('#askOut .sim');
  console.log('risk before', before, 'after photo', after, '| photo read in', ((Date.now() - t0) / 1000).toFixed(1), 's |', note);
  await p.click('#submitAsk'); console.log('submit1:', (await p.textContent('#submitOut')).slice(0, 60));
  await p.fill('input[name=Name]', 'Oyen'); await p.fill('textarea[name=Description]', 'Sweet boy rescued from a car park in Subang, playful and healthy.');
  await p.selectOption('select[name=Gender]', '2');
  await p.click('#submitAsk'); console.log('submit2 (new name/text, same photo):', (await p.textContent('#submitOut')).slice(0, 110));
  await p.screenshot({ path: process.env.HOME + '/work/shots/6_photo_dup.png', fullPage: false });
  console.log('errors:', JSON.stringify(errs)); await b.close();
})();
