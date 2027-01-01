let generation=0,roundSeq=0
function briefData(){
 return {inspiration:$('useRefs').checked,prompt:$('prompt').value,weather:$('weather').value,
   ai:$('engine').value==='ai',demo:$('source').value==='demo',shoes:$('shoes').checked,
   personalize:$('personalize').checked,favor_recent:$('favorRecent').checked,unrated_only:$('unrated').checked}
}
function resetRound(){
 roundSeq++
 $('round').replaceChildren()
 $('compareTaste').disabled=false
}
function showTaste(r){
 const t=r.taste
 $('progressTaste').textContent=t.likes+' likes · '+t.dislikes+' dislikes. '+
   (!t.enabled?'Personalization is off for suggestions. ':
    t.ready?'The personal model is ready for AI ranking. ':
    'The model needs 12 distinct looks with at least 4 likes and 4 dislikes. ')+
   (t.enabled?(t.favor_recent?'A rating carries half its training weight after '+t.half_life_days+' days.':'All training votes carry equal weight.')+' Exact votes still count.':'')
 $('visualTaste').replaceChildren()
 for(const g of t.groups){
   $('visualTaste').append(el('p',g.label+' · '+g.rated_items+' of '+g.size+' pieces rated · '+g.direction+' feedback'))
 }
}
function totals(t){
 return 'Personalized '+t.personal+' · Baseline '+t.baseline+' · Ties '+t.tie
}
$('compareTaste').onclick=async()=>{
 const id=++roundSeq,brief=briefData(),out=$('round')
 $('compareTaste').disabled=true
 out.textContent='Comparing both rankings locally…'
 try{
   const r=await api('outfits/compare','POST',brief)
   if(id!==roundSeq)return
   out.replaceChildren()
   if(r.message){
     out.append(el('p',r.message))
     if(r.totals)out.append(el('p',totals(r.totals)))
     return
   }
   const voteBar=el('section'),pair=el('div'),note=el('p')
   pair.className='pair'
   const pick=async choice=>{
     if(id!==roundSeq)return
     for(const b of voteBar.children)b.disabled=true
     note.textContent='Recording choice…'
     try{
       const result=await api('outfits/choose','POST',{token:r.token,choice,demo:brief.demo})
       if(id===roundSeq)out.replaceChildren(el('strong','Look '+result.personal+' was personalized.'),el('p',totals(result.totals)))
     }catch(e){
       if(id===roundSeq){
         note.textContent=e.message
         for(const b of voteBar.children)b.disabled=false
       }
     }
   }
   for(const [index,items] of r.looks.entries()){
     const frame=composition(items)
     frame.append(el('h3',index?'B':'A'))
     pair.append(frame)
   }
   voteBar.append(action('Prefer A',()=>pick('A'),'primary'),action('Tie',()=>pick('tie'),'link'),action('Prefer B',()=>pick('B'),'primary'))
   out.append(el('h2','Which would you wear?'),pair,voteBar,note)
   out.scrollIntoView({block:'center'})
 }catch(e){if(id===roundSeq)out.textContent=e.message}
 finally{if(id===roundSeq)$('compareTaste').disabled=false}
}
$('prompt').addEventListener('input',resetRound)
$('openCompare').onclick=()=>{
 $('taste').open=true
 $('taste').scrollIntoView({block:'center'})
 $('compareTaste').focus()
}
$('looks').onclick=()=>{
 navigate('stylist','looks')
 generate()
}
function drawLook(look,index,demo){
 const panel=el('article'),head=el('section'),photos=composition(look.items)
 head.append(el('strong','Look '+(index+1)),el('b',look.score.toFixed(1)+' / 100'))
 const list=el('p',look.items.map(garmentName).join(' · '))
 const why=el('details')
 why.append(el('summary','Why this score?'))
 for(const d of look.breakdown){
   const row=el('section')
   row.append(el('strong',d.title),el('div',d.points+' / '+d.max))
   why.append(row,el('p',d.reason))
 }
 const votes=el('section'),note=el('p')
 const choices=[]
 function state(){
   choices.forEach(([button,value])=>button.setAttribute('aria-pressed',String(look.vote===value)))
 }
 for(const [value,label] of [[1,'Like'],[-1,'Dislike']]){
   const button=el('button',label)
   choices.push([button,value]);votes.append(button)
   button.onclick=async()=>{
     choices.forEach(([b])=>b.disabled=true)
     try{
       const answer=await api('outfits/vote','POST',{ids:look.ids,value:look.vote===value?0:value,demo})
       look.vote=answer.vote;state()
       if(demo===($('source').value==='demo')){
         resetRound()
         $('progressTaste').textContent='Rating updated. Suggest again to refresh your model.'
         $('visualTaste').replaceChildren()
       }
       note.textContent=(look.vote?'Saved':'Removed')+' · Suggest again to update rankings.'
     }catch(e){note.textContent=e.message}
     finally{choices.forEach(([b])=>b.disabled=false)}
   }
 }
 state();panel.append(head,photos,list,why,votes,note)
 $('ideas').append(panel)
}
async function generate(rotate=false){
 const id=++generation
 resetRound()
 $('favorRecent').disabled=!$('personalize').checked
 $('progressTaste').textContent=''
 $('visualTaste').replaceChildren()
 const demo=$('source').value==='demo'
 $('ideas').replaceChildren()
 $('summary').textContent='Ranking combinations locally…'
 $('generate').disabled=true
 try{
   const r=await api('outfits','POST',{...briefData(),rotate:rotate===true})
   if(id!==generation)return
   showTaste(r)
   if(rotate===true)loadMemory(false)
   const filters=r.excluded.length?' Excluding '+r.excluded.join(', ')+'.':''
   if(r.missing.length){
     $('summary').textContent=(r.message||'Missing an eligible item in '+r.missing.join(', ')+'. Add clothes or adjust exclusions.')+filters
     if(!demo && !r.message){
       const btn=el('button','Try demo wardrobe')
       btn.onclick=()=>{$('source').value='demo';$('source').dispatchEvent(new Event('change'))}
       $('ideas').append(btn)
     }
     return
   }
   $('summary').textContent=(demo?'Demo · Separate ratings. ':'')+r.considered+' combinations · '+r.ratings+(r.ratings===1?' rating · ':' ratings · ')+(r.learned?'Personal model active. ':'')+(r.outfits.length?'Scores rank these options within this wardrobe.':'No unrated looks left for this request.')+filters
   r.outfits.forEach((look,index)=>drawLook(look,index,demo))
 }catch(e){if(id===generation)$('summary').textContent=e.message}
 finally{if(id===generation)$('generate').disabled=false}
}
$('brief').onsubmit=e=>{e.preventDefault();generate(true)}
for(const key of ['source','engine','shoes','weather','personalize','favorRecent','unrated'])$(key).onchange=generate


async function boardRefresh(){
 const refs=await api('inspiration')
 $('refCount').value=refs.length
 $('gallery').replaceChildren()
 $('useRefs').disabled=!refs.length
 if(!refs.length)$('useRefs').checked=false
 for(const id of refs){
   const card=el('div'),img=el('img'),remove=el('button','Remove')
   img.src='/api/inspiration/'+id;img.loading='lazy';img.alt='Style reference'
   remove.onclick=async()=>{
     try{
       await api('inspiration/'+id,'DELETE')
       await boardRefresh();generate()
     }catch(e){$('refStatus').textContent=e.message}
   }
   card.append(img,remove);$('gallery').append(card)
 }
}
$('importRefs').onclick=async()=>{
 const files=Array.from($('refs').files)
 if(!files.length){$('refStatus').textContent='Choose photos or a ZIP first.';return}
 $('importRefs').disabled=true
 let added=0,skipped=0
 try{
   for(let i=0;i<files.length;i++){
     $('refStatus').textContent='Processing file '+(i+1)+' of '+files.length+' locally…'
     const data=new FormData();data.append('files',files[i])
     const r=await api('inspiration','POST',data)
     added+=r.added;skipped+=r.skipped
   }
   $('refStatus').textContent=added+' added · '+skipped+' duplicates or unsupported files skipped.'
   $('refs').value=''
 }catch(e){$('refStatus').textContent=added+' added. '+e.message}
 finally{
   $('importRefs').disabled=false
   await boardRefresh()
   if(added){$('useRefs').checked=true;$('engine').value='ai';generate()}
 }
}
$('useRefs').onchange=()=>{if($('useRefs').checked)$('engine').value='ai';generate()}
$('engine').addEventListener('change',()=>{if($('engine').value==='rules')$('useRefs').checked=false})
boardRefresh().catch(e=>$('refStatus').textContent=e.message)
const assistant=el('div')
assistant.className='assistant'
assistant.innerHTML='<form id="ask"><input aria-label="Ask your stylist" maxlength="240" required minlength="2" placeholder="What goes with my jeans for college?"><button class="primary">Ask stylist →</button></form><div role="status" id="response"></div>'
$('question').append(assistant)
let turn=0
$('source').addEventListener('change',()=>{turn++;$('response').replaceChildren();$('ask').querySelector('button').disabled=false})
$('ask').onsubmit=async e=>{
 e.preventDefault()
 const id=++turn, out=$('response'),button=e.target.querySelector('button')
 button.disabled=true
 out.textContent='Searching and reasoning locally…'
 try{
  const a=await api('stylist','POST',{question:e.target.querySelector('input').value,demo:$('source').value==='demo',weather:$('weather').value,inspiration:$('useRefs').checked,personalize:$('personalize').checked,favor_recent:$('favorRecent').checked})
  if(id!==turn)return
  loadMemory(false)
  const explanation=el('div'),view=el('div')
  view.className='reply'
  if(a.looks.length){
    const pieces=a.looks[0].items.map(i=>a.sources[i-1])
    view.append(composition(pieces))
    explanation.append(el('h2',outfitName(pieces)))
  }
  view.append(explanation)
  out.replaceChildren(view)
  if(a.generated)explanation.append(el('small','Check the cited items'))
  explanation.append(el('strong',a.answer))
  if(!a.sources.length && !a.looks.length && a.action==='answer' && $('source').value==='mine'){
    const actions=el('div')
    actions.className='row answerActions'
    actions.append(action('Open wardrobe',()=>tab(false),'outline'),action('Add clothes',openUpload,'primary'))
    explanation.append(actions)
  }
  for(const look of a.looks)explanation.append(el('p',look.items.map(i=>'['+i+']').join(' + ')+' · '+look.score+'/100'))
  const gallery=el('div');gallery.className='sources'
  a.sources.forEach((item,i)=>{
    const card=el('div')
    const title=el('strong',(a.answer.includes('[')?'['+(i+1)+'] ':'')+garmentName(item))
    card.append(picture(item),title)
    if(item.labels.Brand && item.labels.Brand!=='Unknown')card.append(el('small',item.labels.Brand))
    gallery.append(card)
  })
  const log=el('details');log.append(el('summary','How this was answered'))
  for(const step of a.trace)log.append(el('p',step.tool+' · '+step.detail))
  out.append(gallery,log)
 }catch(err){if(id===turn)out.textContent=err.message}
 finally{if(id===turn)button.disabled=false}
}
