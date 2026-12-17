// Synthetic DOM contract test, not a browser render or UI workaround.
const fs=require('fs'),vm=require('vm');
const path='C:/Users/pc123/.codex/visualizations/2026/07/27/019fa174-a08d-7da1-8890-5fe96cff4ca1/two-docking-paths.html';
const html=fs.readFileSync(path,'utf8');
const scripts=[...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const payload=JSON.parse(scripts.find(x=>x[1].includes('application/json'))[2]);
const elements=new Map();
function element(id){if(elements.has(id))return elements.get(id);const e={id,style:{},attrs:{},children:[],checked:['mfd-native','mfd-contacts'].includes(id),value:'0',textContent:'',append(...x){this.children.push(...x)},replaceChildren(){this.children=[]},setAttribute(k,v){this.attrs[k]=v},getBoundingClientRect(){return {width:id==='mfd-scene'?736:340,height:360,left:0,top:0}},setPointerCapture(){}};elements.set(id,e);return e;}
const canvas=new Proxy({}, {get:(_,k)=>()=>{}});
element('mfd-scene').getContext=()=>canvas;
element('mfd-data').textContent=JSON.stringify(payload);
let tick;
const context={console,document:{getElementById:element,createElement:t=>element('new-'+t),createElementNS:(_,t)=>({...element('svg-'+t),style:{},attrs:{},children:[]}),documentElement:{}},
 window:{devicePixelRatio:1},getComputedStyle:()=>({color:'rgb(80,120,160)',font:'14px sans-serif'}),
 ResizeObserver:class{observe(){}},MutationObserver:class{observe(){}},setInterval:f=>{tick=f;return 1},clearInterval:()=>{tick=null}};
vm.runInNewContext(scripts.find(x=>!x[1].includes('application/json'))[2],context,{timeout:10000});
for(let c=0;c<2;c++){
 element('mfd-case').onchange({target:{value:String(c)}});
 for(let k=0;k<=20;k++)element('mfd-range').oninput({target:{value:String(k)}});
 if(!element('mfd-live').textContent.includes(payload[c].metrics.pose[20].toFixed(3)))throw Error('WRONG_ENDPOINT');
 element('mfd-play').onclick();
 while(tick)tick();
 if(element('mfd-play').textContent!=='播放21节点')throw Error('PLAYBACK_NOT_STOPPED');
}
for(const width of [320,736]){element('mfd-scene').getBoundingClientRect=()=>({width,height:360,left:0,top:0});element('mfd-view').onclick();}
console.log(JSON.stringify({status:'SYNTHETIC_DOM_INTERACTIONS_PASS',cases:2,node_selections:42,playback_ends:true,browser_render_tested:false,bytes:Buffer.byteLength(html)}));
