"use strict";
const sharedData=window.DBGCDatasets.smdd.data;
const sharedBytes=Uint8Array.from(atob(window.DBGCDatasets.smdd.encoded),c=>c.charCodeAt(0));
const sharedScores=new DataView(sharedBytes.buffer);
const sharedScore=(m,d)=>sharedScores.getFloat64(8*(m*sharedData.d.length+d),true);
const sharedKnown=new Set(sharedData.known);
const diseaseIDs=['D010510','D010300','D000544','D002446','D043183','D003424','D003093','D014511'];
const sharedDiseases=diseaseIDs.map(id=>sharedData.d.findIndex(d=>d[1]===id)).filter(i=>i>=0);
const $=id=>document.getElementById(id);
let sharedRows=[];
function node(tag,text){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n}
for(const d of sharedDiseases){
 const label=node('label'),check=node('input');check.type='checkbox';check.value=d;check.checked=true;
 label.append(check,node('span',sharedData.d[d][0]));$('disease-picks').append(label);check.onchange=analyze;
}
function analyze(){
 const selected=Array.from(document.querySelectorAll('#disease-picks input:checked'),n=>Number(n.value));
 const members=new Map();
 for(const d of selected){
  const top=sharedData.m.map((_,m)=>m).sort((a,b)=>sharedScore(b,d)-sharedScore(a,d)||a-b).slice(0,15);
  for(const [i,m] of top.entries()){
   if(!members.has(m))members.set(m,[]);
   members.get(m).push({d,rank:i+1,score:sharedScore(m,d)});
  }
 }
 sharedRows=Array.from(members,([m,hits])=>({m,hits,mean:hits.reduce((s,h)=>s+h.score,0)/hits.length})).filter(r=>r.hits.length>=2).sort((a,b)=>b.hits.length-a.hits.length||b.mean-a.mean||a.m-b.m);
 $('shared-count').textContent=sharedRows.length+' shared metabolites across '+selected.length+' selected diseases';
 $('shared-results').replaceChildren();$('shared-network').replaceChildren();$('shared-csv').disabled=!sharedRows.length;
 if(!sharedRows.length){$('shared-results').append(node('p',selected.length<2?'Select at least two diseases.':'No metabolites occur in two or more top-15 lists.'));return}
 const table=node('table'),head=table.createTHead().insertRow();
 for(const title of ['Disease','Metabolite','Shared diseases','Rank','Score','Record'])head.append(node('th',title));
 const body=table.createTBody();
 for(const d of selected){
  const group=sharedRows.filter(r=>r.hits.some(h=>h.d===d)).map(r=>({r,h:r.hits.find(h=>h.d===d)})).sort((a,b)=>a.h.rank-b.h.rank);
  group.forEach(({r,h},i)=>{
   const tr=body.insertRow();
   if(i===0){const td=tr.insertCell();td.rowSpan=group.length;td.className='disease-group';td.append(node('strong',sharedData.d[d][0]),node('small',sharedData.d[d][1]));}
   const td=tr.insertCell();td.append(node('span',sharedData.m[r.m][0]),node('small',sharedData.m[r.m][1]));
   tr.insertCell().textContent=r.hits.length+' / '+selected.length;
   tr.insertCell().textContent='#'+h.rank;tr.insertCell().textContent=h.score.toFixed(5);
   const badge=node('span',sharedKnown.has(d*sharedData.m.length+r.m)?'Recorded':'Unrecorded');badge.className='state'+(sharedKnown.has(d*sharedData.m.length+r.m)?' y':'');tr.insertCell().append(badge);
  });
 }
 $('shared-results').append(table);drawNetwork(selected);
}
function drawNetwork(selected){
 const xml='http://www.w3.org/2000/svg',svg=document.createElementNS(xml,'svg');
 const height=Math.max(420,Math.ceil(sharedRows.length/2)*54+100,selected.length*105+90);
 svg.setAttribute('viewBox','0 0 1200 '+height);svg.setAttribute('class','shared-svg');svg.setAttribute('role','img');svg.setAttribute('aria-label','Diseases in the center with shared metabolites on both sides');
 const add=(tag,attrs,text)=>{const n=document.createElementNS(xml,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;svg.append(n);return n};
 const ys=new Map(selected.map((d,i)=>[d,70+i*(height-150)/Math.max(1,selected.length-1)]));
 const positions=sharedRows.map((r,i)=>{const left=i%2===0,count=left?Math.ceil(sharedRows.length/2):Math.floor(sharedRows.length/2);return {r,left,x:left?310:890,y:55+Math.floor(i/2)*(height-110)/Math.max(1,count-1)}});
 const colors=['#5f9f99','#7c9caf','#86a077','#a68d76','#8691b4','#ae889a','#8d9c73','#7daca5'];
 for(const {r,x,y} of positions)for(const h of r.hits){
  const left=x<600;add('path',{d:`M ${x} ${y} C ${left?440:760} ${y},${left?490:710} ${ys.get(h.d)},600 ${ys.get(h.d)}`,stroke:colors[selected.indexOf(h.d)%colors.length],'stroke-width':1.4,'stroke-opacity':.6,fill:'none'});
 }
 for(const {r,left,x,y} of positions){
  add('circle',{'data-kind':'metabolite',cx:x,cy:y,r:6,fill:'#167b70'});
  const name=sharedData.m[r.m][0];const t=add('text',{x:x+(left?-14:14),y:y+5,'text-anchor':left?'end':'start',fill:'#1d394b','font-size':15},name.length>39?name.slice(0,38)+'…':name);
  const title=document.createElementNS(xml,'title');title.textContent=name;t.append(title);
 }
 for(const d of selected){
  const y=ys.get(d);add('circle',{'data-kind':'disease',cx:600,cy:y,r:13,fill:'#173f54',stroke:'#fff','stroke-width':3});
  add('rect',{x:480,y:y+18,width:240,height:30,rx:8,fill:'#fff','fill-opacity':.96});
  add('text',{x:600,y:y+38,'text-anchor':'middle',fill:'#173f54','font-size':16,'font-weight':600},sharedData.d[d][0]);
 }
 $('shared-network').append(svg);
}
$('shared-csv').onclick=()=>{
 const q=v=>'"'+String(v).replaceAll('"','""')+'"';
 const rows=[['Disease','MeSH ID','Metabolite','HMDB ID','Shared disease count','Rank within top 15','Score','Recorded in association matrix']];
 const selected=Array.from(document.querySelectorAll('#disease-picks input:checked'),n=>Number(n.value));
 for(const d of selected){
  const group=sharedRows.filter(r=>r.hits.some(h=>h.d===d)).map(r=>({r,h:r.hits.find(h=>h.d===d)})).sort((a,b)=>a.h.rank-b.h.rank);
  for(const {r,h} of group)rows.push([sharedData.d[d][0],sharedData.d[d][1],sharedData.m[r.m][0],sharedData.m[r.m][1],r.hits.length,h.rank,h.score,sharedKnown.has(d*sharedData.m.length+r.m)?'Yes':'No']);
 }
 const url=URL.createObjectURL(new Blob(['\uFEFF'+rows.map(r=>r.map(q).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));const a=node('a');a.href=url;a.download='MSGL–BSF-SMDD-shared-metabolites.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),10000);
};
analyze();
