const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1280, height: 800 } });
  const errs = []; p.on('pageerror', e => errs.push(e.message)); p.on('console', m => m.type()==='error' && errs.push(m.text()));
  await p.goto('http://localhost:8765/'); await p.waitForSelector('#askOut h3');
  await p.screenshot({ path: process.env.HOME+'/work/shots/1_rescuer.png' });
  await p.selectOption('select[name=Vaccinated]', '1'); await p.fill('input[name=Age]', '2'); await p.waitForTimeout(200);
  const ask = await p.textContent('#askOut h3'); console.log('ask after edit:', ask);
  await p.click('#submitAsk'); console.log('submit1:', (await p.textContent('#submitOut')).slice(0, 40));
  await p.click('#submitAsk'); console.log('submit2:', (await p.textContent('#submitOut')).slice(0, 40));
  await p.click('nav button[data-tab=donor]'); await p.click('[data-give]'); console.log('checkout:', (await p.textContent('#checkout')).slice(0, 80));
  await p.screenshot({ path: process.env.HOME+'/work/shots/2_donor.png' });
  for (let k = 0; k < 6; k++) await p.click('[data-give]'); console.log('rate:', (await p.textContent('#checkout')).slice(0, 30));
  await p.click('nav button[data-tab=sponsor]'); await p.fill('#budget', '2500'); await p.dispatchEvent('#budget','input');
  console.log('sponsor:', (await p.textContent('#sponsorOut p')).slice(0, 80)); await p.screenshot({ path: process.env.HOME+'/work/shots/3_sponsor.png' });
  await p.click('nav button[data-tab=clinic]'); const d = await p.$('[data-done]'); if (d) { await d.click(); console.log('receipt:', (await p.textContent('#receipt h3'))); }
  await p.screenshot({ path: process.env.HOME+'/work/shots/4_clinic.png' });
  await p.setViewportSize({ width: 390, height: 844 }); await p.click('nav button[data-tab=rescuer]'); await p.screenshot({ path: process.env.HOME+'/work/shots/5_mobile.png' });
  console.log('errors:', JSON.stringify(errs)); await b.close();
})();
