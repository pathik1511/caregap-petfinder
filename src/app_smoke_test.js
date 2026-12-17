// Smoke test: load app logic in Node with a minimal DOM stub is heavy; instead test the pure functions by eval.
const fs=require('fs'); const M=require('../app/model.js'); global.LongStay=M;
const src=fs.readFileSync('app/app.js','utf8').split('// ---------- wiring')[0].replace(/const \$ = .*\n/,'const $=()=>({value:1000});\n');
eval(src+';global.setModel=m=>{MODEL=m};global.T={priceAsk,risk,allocate,DEMO,scoreDemo,ITEMS:()=>ITEMS};');
setModel(JSON.parse(fs.readFileSync('app/model.json')));
const kitten={Type:2,Age:2,Quantity:3,Vaccinated:2,Dewormed:2,Sterilized:2};
const a=T.priceAsk(kitten); console.log('kitten litter ask',a.total,'held',a.held,'payable',a.payableNow);
console.assert(a.total===3*(50+5+120)&&a.held===360,'pricing');
const edge={Type:1,Age:0,Quantity:1,Vaccinated:1,Dewormed:1,Sterilized:1}; console.assert(T.priceAsk(edge).total===0,'no gap');
T.scoreDemo(); const it=T.ITEMS(); console.log('demo items',it.length,'risks',it.map(i=>i.p.toFixed(2)).join(','));
for (const B of [0,200,1000,100000]) { const f=T.allocate(it,B); const s=it.filter(i=>f.has(i.id)).reduce((x,i)=>x+i.ask.payableNow,0); console.assert(s<=B,'budget'); console.log('B',B,'funded',f.size,'spent',s); }
const weird=Object.assign({},T.DEMO[0],{Age:999,Description:'',Name:''}); console.log('edge risk',T.risk(weird).toFixed(3));
console.log('SMOKE OK');
// safeguards
global.DEMO=T.DEMO; const src2=require('fs').readFileSync('app/app.js','utf8');
const fnSrc=src2.slice(src2.indexOf('const grams'),src2.indexOf('function submitAsk'));
eval(fnSrc.replace('let REGISTRY = null;','var REGISTRY = null;')+';global.dupCheck=dupCheck;');
const m0=T.DEMO[0]; const near=Object.assign({},m0,{Description:m0.Description+' Please contact me for details.',Name:'X'});
console.assert(dupCheck(near).s>=0.55,'dup caught'); const diff=Object.assign({},m0,{Description:'Completely different words about a big brown dog'});
console.assert(dupCheck(diff).s<0.55,'non-dup passes'); console.log('dup near',dupCheck(near).s.toFixed(2),'diff',dupCheck(diff).s.toFixed(2));
