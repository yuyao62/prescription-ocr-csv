const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync(require('node:path').join(__dirname,'../index.html'),'utf8');
const context=vm.createContext({Math,Uint8Array,Float32Array,Int32Array,Set});
for(const [start,end] of [['  function median(', '  function findPills('],['  function supplementColoredPills(', '  function drawPills(']])vm.runInContext(html.slice(html.indexOf(start),html.indexOf(end)),context);
const w=300,h=220,image=new Uint8Array(w*h*4);for(let p=0;p<w*h;p++){image[p*4]=image[p*4+1]=image[p*4+2]=130;image[p*4+3]=255;}
function triangle(cx,cy){for(let y=-15;y<=15;y++)for(let x=-15;x<=15;x++)if(Math.abs(x)<(y+16)/2){const i=((cy+y)*w+cx+x)*4;image[i]=245;image[i+1]=105;image[i+2]=20;}}
for(const [x,y] of [[60,65],[135,65],[210,65],[95,150],[180,150]])triangle(x,y);
context.image=image;context.w=w;context.h=h;
const run=markers=>{context.markers=markers;return vm.runInContext('supplementColoredPills(image,w,h,markers)',context);};
const a=run([]);assert.equal(a.length,5);assert(a.every(p=>p.uncertain&&p.origin==='color'));
const ai={x:a[0].x,y:a[0].y,kind:'tablet',score:.8};assert.equal(run([ai]).length,5,'Do not duplicate an AI tablet');assert.equal(ai.origin,undefined,'Do not mutate cached AI points');
const capsule={x:135,y:65,x0:35,y0:40,x1:235,y1:90,kind:'capsule',score:.8};assert.equal(run([capsule]).length,3,'Keep a detected multicolor capsule whole');
const blank=new Uint8Array(image.length).fill(128);context.image=blank;assert.equal(run([]).length,0,'No candidates on uniform background');
console.log('PASS: colored tablets, fusion deduplication, immutable AI results, capsules, uniform background');
