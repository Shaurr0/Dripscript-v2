'use strict'
const $ = id => document.getElementById(id)
const pct = x => (100*x).toFixed(1)+'%'
const delta = x => (x>0?'+':'')+(100*x).toFixed(1)+' pp'
const names = {garment:'Garment types',family:'Product groups',shoes:'Footwear'}
let dataset = 'garment', method = 'classifier', selected = 0
function classStats(matrix,i){
 const row=matrix[i], n=row.reduce((a,b)=>a+b,0)
 const predicted=matrix.reduce((a,r)=>a+r[i],0), hits=row[i]
 return {n,hits,precision:hits/(predicted||1),recall:hits/n,f1:2*hits/(n+predicted)}
}
function render(reset=false){
 const data=results[dataset], labels=data.labels, run=data[method], base=data.baseline
 const m=run.confusion
 const rows=labels.map((name,i)=>{
   const stats=classStats(m,i)
   return {name,i,...stats,gain:stats.f1-classStats(base.confusion,i).f1}
 })
 if(reset)selected=rows.reduce((a,b)=>a.f1<b.f1?a:b).i
 const count=rows.reduce((sum,r)=>sum+r.n,0)
 $('source').href='../reports/'+data.file
 $('title').textContent=names[dataset]
 $('sample').textContent='Polyvore · '+count.toLocaleString('en-US')+' test photos · '+labels.length+' classes · '+data.per_group.test+' photos per class'
 document.querySelectorAll('button[data-id]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===dataset))
 document.querySelectorAll('[data-method]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.method===method))
 $('metrics').innerHTML=[['Accuracy','accuracy'],['Macro F1','macro_f1'],['Macro precision','macro_precision'],['Macro recall','macro_recall']].map(([title,key])=>
  '<div class="metric"><small>'+title.toUpperCase()+'</small><b>'+pct(run[key])+'</b><span>'+(method==='baseline'?'Prompt baseline':delta(run[key]-base[key])+' vs prompts')+'</span></div>').join('')
 $('label').replaceChildren(...labels.map((v,i)=>new Option(v,i,false,i===selected)))
 const normal=$('percent').checked
 $('matrix').innerHTML='<thead><tr><th>Actual ↓</th>'+labels.map(v=>'<th scope="col"><span>'+v+'</span></th>').join('')+'</tr></thead><tbody>'+m.map((row,i)=>
  '<tr><th scope="row"><button data-row="'+i+'" aria-pressed="'+(i===selected)+'">'+labels[i]+'</button></th>'+row.map((n,j)=>{
   const fraction=n/rows[i].n, tone=i===j?'48,59,84':'161,66,40'
   const a=n ? .16+.84*Math.sqrt(fraction):0
   const info=labels[i]+' → '+labels[j]+': '+n+' of '+rows[i].n
   return '<td title="'+info+'" aria-label="'+info+'" style="background:'+(n?'rgba('+tone+','+a+')':'#f1ebe4')+';color:'+(a>.68?'white':'inherit')+'">'+(n?(normal?Math.round(fraction*100)+'%':n):'')+'</td>'
  }).join('')+'</tr>').join('')+'</tbody>'
 const r=rows[selected]
 const misses=m[selected].map((n,i)=>({n,i})).filter(v=>v.i!==selected&&v.n).sort((a,b)=>b.n-a.n)
 $('detail').innerHTML='<h3>'+r.hits+' / '+r.n+' correct</h3><p>'+r.name+' · '+(method==='baseline'?'CLIP prompts':'Trained classifier')+'</p>'+
  ['precision','recall','f1'].map(key=>'<div class="row"><span>'+({precision:'Precision',recall:'Recall',f1:'F1'})[key]+'</span><b>'+pct(r[key])+'</b></div><div class="bar"><div style="width:'+pct(r[key])+'"></div></div>').join('')+
  '<h4>Predicted instead</h4>'+(misses.map(v=>'<div class="row miss"><span>'+labels[v.i]+'</span><b>'+v.n+'</b></div>').join('')||'<p>No misses for this class.</p>')
 const sort=$('sort').value
 rows.sort((a,b)=>sort==='name'?a.name.localeCompare(b.name):sort==='gain'?b.gain-a.gain:a.f1-b.f1)
 $('classes').tBodies[0].innerHTML=rows.map(v=>'<tr><th scope="row">'+v.name+'</th><td>'+v.n+'</td><td>'+pct(v.precision)+'</td><td>'+pct(v.recall)+'</td><td>'+pct(v.f1)+'</td><td>'+delta(v.gain)+'</td></tr>').join('')
 $('live').innerHTML=''
 if(data.scanner){
  const s=data.scanner.total
  const check=data.scanner.per_class[r.name]
  if(check){
   const note=document.createElement('p')
   note.textContent='Scanner check for '+r.name+' · '+check.before+' of '+check.photos+' correct before, '+check.after+' after.'
   $('detail').append(note)
  }
  $('live').innerHTML='<h2>Full scanner check</h2><p>On '+s.photos+' test photos from the 13 named types, exact single-item matches changed from <b>'+s.before+' to '+s.after+'</b> with the additional classifier. It contributed to '+s.used+' scans, correcting '+s.gained+' and losing '+s.lost+' previously correct labels. Extra or missing cards count as misses. This check uses a subset of the benchmark above.</p>'
 }
}
document.querySelectorAll('[data-id]').forEach(b=>b.onclick=()=>{dataset=b.dataset.id;render(true)})
document.querySelectorAll('[data-method]').forEach(b=>b.onclick=()=>{method=b.dataset.method;render()})
$('matrix').onclick=e=>{
 const b=e.target.closest('button')
 if(b){selected=Number(b.dataset.row);render();$('matrix').querySelector('[aria-pressed=true]').focus({preventScroll:true})}
}
$('label').onchange=e=>{selected=Number(e.target.value);render()}
$('sort').onchange=$('percent').onchange=()=>render()
render(true)
