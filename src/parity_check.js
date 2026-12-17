// Parity: JS scorer vs scikit-learn on 300 unlabelled Kaggle test.csv rows. Usage: node src/parity_check.js
const fs = require('fs'); const M = require('../app/model.js');
const model = JSON.parse(fs.readFileSync('app/model.json')); const s = JSON.parse(fs.readFileSync('logs/parity_sample.json'));
let maxd = 0; s.X.forEach((x, i) => { maxd = Math.max(maxd, Math.abs(M.longStayRisk(model, x) - s.p[i])); });
const out = { rows: s.X.length, max_abs_diff: maxd }; console.log(JSON.stringify(out)); fs.writeFileSync('logs/parity_result.json', JSON.stringify(out));
