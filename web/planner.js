let draft=null, revision=0
const report=$('report'),statusLine=$('planStatus')
let usageItem=null
$('lab').onclick=()=>navigate('planner','lab')
$('choice').append($('collection'))
$('collection').onchange=()=>{invalidate();usageItem=null}
for(const [mode,name] of [['buy','Check a purchase'],['pack','Pack a trip'],['stats','Wardrobe analytics']]){
 const b=el('button',name)
 b.dataset.mode=mode
 b.onclick=()=>{
   $('task').value=mode;$('task').onchange()
   if(mode==='stats')$('planForm').requestSubmit()
 }
 $('planTabs').append(b)
}
function openUsage(key){
  navigate('planner','lab')
  $('collection').value='mine'
  $('task').value='stats'
  $('task').onchange()
  usageItem=key
  $('planForm').requestSubmit()
}
function invalidate(){
 revision++;report.replaceChildren();statusLine.textContent=''
 $('analyze').disabled=false
}
$('planForm').oninput=invalidate
$('task').onchange=()=>{
 const m=$('task').value
 for(const b of $('planTabs').children)b.classList.toggle('active',b.dataset.mode===m)
 $('planHeading').textContent={buy:'Check a purchase',pack:'Trip details',stats:'Match settings'}[m]
 $('trip').hidden=m!=='pack';$('purchase').hidden=m!=='buy'
 $('analyze').textContent={buy:'Check purchase',pack:'Build packing list',stats:'Show analytics'}[m]
 for(const id of ['kg','days'])$(id).disabled=m!=='pack'
}
$('task').onchange()
for(const id of ['candidate','role'])$(id).onchange=()=>{draft=null;$('attributes').replaceChildren()}
$('previewBuy').onclick=async()=>{
 const file=$('candidate').files[0]
 if(!file){statusLine.textContent='Choose a garment photo first.';return}
 invalidate();const token=revision
 const data=new FormData();data.append('photo',file);data.append('mode',$('role').value)
 $('previewBuy').disabled=true;statusLine.textContent='Scanning locally…'
 try{
   const result=await queuedScan(data)
   if(token!==revision)return
   draft=result.items[0]
   const fields=el('div');fields.className='fields'
   for(const [key,value] of Object.entries(draft.labels)){
     const label=el('label',key),input=el('input')
     input.value=value;input.oninput=()=>draft.labels[key]=input.value
     label.append(input);fields.append(label)
   }
   $('attributes').replaceChildren(picture(draft),fields)
   statusLine.textContent='Check the labels, then select Check purchase.'
 }catch(e){statusLine.textContent=e.message}finally{$('previewBuy').disabled=false}
}
function title(row){return row.color+' '+row.kind}
function tile(row,caption){
 const box=el('div'),img=el('img')
 img.src=row.image;img.alt=title(row);img.loading='lazy'
 box.append(img,el('strong',title(row)),el('p',caption))
 return box
}
function cards(rows,caption){
 const grid=el('div');grid.className='planGrid'
 rows.forEach((r,i)=>grid.append(tile(r,caption(r,i))))
 report.append(grid)
}
function heading(text){report.append(el('h3',text))}
function renderPlan(data,req){
 const index=Object.fromEntries(data.cards.map(c=>[c.id,c]))
 const subtitle=data.edges.length+' of '+data.total+' top–bottom pairs score at least '+req.threshold+'.'
 if(!data.cards.length&&req.mode!=='buy'){
   statusLine.textContent='Add a top and bottom to start planning, or try the demo wardrobe.'
   return
 }
 statusLine.textContent=(req.demo?'Demo · ':'')+subtitle+' Scores are relative, not probabilities.'
 if(data.buy){
   const b=data.buy
   heading(b.verdict)
   report.append(el('p',b.matches.length+' of '+b.possible+' new pairs qualify. '+b.before+' existing pairs qualify on the same scale. '+b.unlocked.length+' pieces gain their first match.'))
   if(b.alternatives.length){
     heading('Other colors to consider')
     report.append(el('p',b.alternatives.map(x=>x.color+' (+'+x.gain+' pairs)').join(' · ')),
       el('p','Estimate from color rules alone. The photo and all other scores stay fixed.'))
   }
   if(b.matches.length){
     heading('Wear it with')
     cards(b.matches.map(e=>index[e.ids.find(k=>k!==req.draft)]),(r,i)=>b.matches[i].score+'/100'+(b.unlocked.includes(r.id)?' · First match':''))
   }
   if(b.similar.length){
     heading('Closest pieces you own')
     cards(b.similar.map(s=>index[s.id]),(r,i)=>'Visual similarity '+b.similar[i].similarity)
     report.append(el('p','Similarity of 0.88 or more flags possible duplication. Check the photos before deciding.'))
   }
   return
 }
 if(data.pack){
   const p=data.pack
   heading(p.looks.length+' / '+req.days+' days · '+p.grams+' g of '+req.grams+' g')
   if(!p.optimal)report.append(el('p','Time limit reached. A lighter combination may exist.'))
   if(p.looks.length<req.days)report.append(el('p','For more days, try increasing the weight budget, lowering the score cutoff or adding more clothes.'))
   const itinerary=el('div')
   itinerary.className='planGrid'
   for(const [day,look] of p.looks.entries()){
     const frame=el('div')
     const items=look.ids.map(k=>({...index[k],labels:{Color:index[k].color,Type:index[k].kind}}))
     frame.append(el('strong','Day '+(day+1)),composition(items),el('p',items.map(garmentName).join(' + ')),el('small',look.score+'/100'))
     itinerary.append(frame)
   }
   report.append(itinerary)
   heading('Pack these pieces')
   cards(p.ids.map(k=>index[k]),r=>r.grams+' g'+(r.estimated?' · estimate':''))
   return
 }
 const pieces=data.cards.filter(c=>['Top','Bottom'].includes(c.part)).sort((a,b)=>b.matches-a.matches)
 const colors=new Map()
 for(const c of data.cards)colors.set(c.color,(colors.get(c.color)||0)+1)
 heading('Color distribution')
 report.append(el('p',[...colors].map(([k,n])=>k+' × '+n).join('  ·  ')||'No saved garments yet.'))
 const missing=['Top','Bottom','Shoes'].filter(s=>!data.cards.some(r=>r.part===s))
 if(missing.length)report.append(el('p','Missing categories · '+missing.join(', ')))
 heading('Compatibility map')
 report.append(el('p','Select a garment to see its qualifying matches. Shoes are excluded from pair scores.'))
 if(pieces.length){
  const select=el('select'),matches=el('div')
  select.setAttribute('aria-label','Explore connections')
  for(const c of pieces)select.append(new Option(title(c)+' · '+c.matches+' matches',c.id))
  select.onchange=()=>{
    matches.replaceChildren()
    const links=data.edges.filter(e=>e.ids.includes(select.value))
    matches.append(tile(index[select.value],'Selected'))
    for(const e of links)matches.append(tile(index[e.ids.find(k=>k!==select.value)],'↔ '+e.score+'/100'))
  }
  matches.className='planGrid';report.append(select,matches);select.onchange()
 }
 heading('Wear and cost')
 const tracked=data.cards.filter(c=>c.wears!==null).sort((a,b)=>a.wears-b.wears)
 report.append(el('p',tracked.length?'Least worn among tracked pieces · '+title(tracked[0])+' ('+tracked[0].wears+' wears)':'No wear counts recorded. Unknown counts are excluded.'))
 for(const c of data.cards){
   const box=el('details')
   box.append(el('summary',title(c)+' · '+c.grams+' g'+(c.estimated?' estimated':'')+' · '+(c.costPerWear===null?'Cost per wear unavailable':'₹'+c.costPerWear+' / wear')))
   if(!req.demo){
    const inputs={}
    for(const [k,v] of Object.entries({price:'Price (₹)',wears:'Times worn',grams:'Weight (g)'})){
     const label=el('label',v),input=el('input');input.type='number';input.min=0;input.value=k==='grams'&&c.estimated?'':c[k]??'';if(k==='grams')input.placeholder=c.grams+' estimated'
     label.append(input);box.append(label);inputs[k]=input
    }
    const save=el('button','Save details'),note=el('p')
    save.onclick=async()=>{
     try{
      await api('items/'+c.id+'/usage','PUT',Object.fromEntries(Object.entries(inputs).map(([k,v])=>[k,v.value===''?null:Number(v.value)])))
      $('planForm').requestSubmit()
     }catch(e){note.textContent=e.message}
    }
    box.append(save,note)
   }else box.append(el('p','Edit usage on your own garments.'))
   report.append(box)
   if(c.id===usageItem){box.open=true;box.scrollIntoView({block:'center'});usageItem=null}
 }
}
$('planForm').onsubmit=async e=>{
 e.preventDefault();invalidate();const token=revision
 const req={mode:$('task').value,demo:$('collection').value==='demo',threshold:Number($('threshold').value),weather:$('climate').value}
 if(req.mode==='buy'){
   if(!draft){statusLine.textContent='Scan a candidate first.';return}
   req.draft=draft.id;req.labels=draft.labels
 }
 if(req.mode==='pack'){req.days=Number($('days').value);req.grams=Math.round(1000*Number($('kg').value))}
 $('analyze').disabled=true;statusLine.textContent='Comparing garments locally…'
 try{const data=await api('intelligence','POST',req);if(token===revision)renderPlan(data,req)}
 catch(err){if(token===revision)statusLine.textContent=err.message}
 finally{if(token===revision)$('analyze').disabled=false}
}