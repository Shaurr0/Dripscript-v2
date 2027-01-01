const $ = id => document.getElementById(id)
const el = (tag,text) => {const e=document.createElement(tag);e.textContent=text??'';return e}
let archived=false,part='',seq=0,serial=0
async function api(url,method='GET',data){
  const o={method,headers:{'X-Wardrobe-Session':document.querySelector('meta[name="wardrobe-session"]').content}}
  if(data instanceof FormData)o.body=data
  else if(data){o.body=JSON.stringify(data);o.headers['Content-Type']='application/json'}
  const r=await fetch('/api/'+url,o)
  if(r.status===401){leaveWardrobe();throw Error('Session expired')}
  if(!r.ok){const msg=await r.json().catch(()=>({}));throw Error(typeof msg.detail==='string'?msg.detail:'Request failed ('+r.status+'). Try again.')}
  return r.json()
}
function picture(item){
 const img=el('img');img.src=item.image;img.alt=item.labels.Type;img.loading='lazy';return img
}
async function refresh(){
 const id=++seq
 try{
  const semantic=$('method').value==='search' && $('search').value.trim()
  if(semantic)$('count').textContent='Ranking garments locally…'
  let items=await api((semantic?'search?':'items?')+new URLSearchParams({q:$('search').value,archived}))
  if(seq!==id)return
  const category=item=>/jacket|overshirt|coat|blazer/i.test(item.labels.Type)?'Outerwear':item.slot||item.part
  if(part)items=items.filter(item=>category(item)===part)
  $('sort').disabled=Boolean(semantic)
  if(!semantic&&$('sort').selectedIndex===1)items.reverse()
  if(!semantic&&$('sort').selectedIndex===2)items.sort((a,b)=>a.labels.Color.localeCompare(b.labels.Color))
  $('grid').replaceChildren()
  $('count').textContent=items.length?items.length+' garment'+(items.length===1?'':'s'):part||$('search').value?'No matches. Try another filter.':archived?'Your archive is empty.':'Add your first garment to start your wardrobe.'
  if(semantic && items.length)$('count').textContent='Closest matches first · '+items.length+' eligible garments'
  for(const item of items){
    const card=el('button');card.className='card'
    const meta=el('div',[item.labels.Color,item.labels.Pattern,item.labels.Fit||item.labels.Cut].filter(x=>x&&x!=='Unknown').join(' · '));meta.className='meta'
    if(item.labels.Brand!=='Unknown')meta.textContent+=' · '+item.labels.Brand
    card.append(picture(item),el('strong',item.labels.Type),meta)
    if(item.reviewType)card.append(el('small','Check type before styling'))
    card.onclick=()=>{openPanel(garmentName(item),false);review(item,false)}
    const entry=el('div')
    entry.className='wardrobeEntry'
    entry.append(card,lensButton(item))
    $('grid').append(entry)
  }
 }catch(e){$('count').textContent=e.message}
}
function openPanel(title,upload){
 $('title').textContent=title;$('notice').textContent='';$('reviews').replaceChildren()
 $('upload').hidden=!upload;$('modal').showModal();$('modal').scrollTop=0
}
function review(item,draft,onType){
 const form=el('form'),fields=el('div'),values={}
 fields.className='fields'
 form.className='review'
 const preview=el('div'),editor=el('div'),photo=picture(item)
 preview.className='preview';editor.className='editor'
 photo.loading='eager'
 const original=item.original||item.image
 const cut=draft?item.cutout:item.original&&item.original!==item.image
 const display=draft?item.image+'?display=true':item.image
 let useCutout=Boolean(cut)
 preview.append(photo)
 if(cut){
   const tabs=el('nav')
   const change=show=>{
     useCutout=show
     photo.src=show?display:original
     showCut.setAttribute('aria-pressed',String(show))
     showPhoto.setAttribute('aria-pressed',String(!show))
   }
   const showCut=action('Cutout',()=>change(true))
   const showPhoto=action('Original photo',()=>change(false))
   tabs.append(showCut,showPhoto)
   preview.append(tabs,el('p',draft?'Choose the wardrobe view. The original crop is also saved for analysis.':'The original crop is used for analysis.'))
   change(true)
 }
 const heading=el('h3')
 function setHeading(type){
   const name=item.part==='Item' && type && type!=='Unknown'?type:item.part
   heading.textContent=draft?name+' details':'Item details'
 }
 setHeading(item.labels.Type)
 editor.append(heading,fields)
 if(draft && item.retained?.length)editor.prepend(el('p','Kept from your saved item \u00b7 '+item.retained.join(', ')))
 if(item.reviewType)editor.prepend(el('p','This older scan has conflicting labels. Correct Type to use it in outfits, or scan the full photo again.'))
 form.append(preview,editor)
 if(!draft){
   const tools=el('details');tools.append(el('summary','Local analysis and tag scan'),localTools(item,values))
   photo.after(lensButton(item))
   tools.append(tagReader(values));preview.append(tools)
 }
 for(const [k,v] of Object.entries(item.labels)){
   const label=el('label',k),input=el('input')
   input.value=v;input.required=true;input.maxLength=100;values[k]=input;label.append(input)
   if(item.menus?.[k]){
     const list=el('datalist');list.id='choices'+serial++;input.setAttribute('list',list.id)
     for(const choice of [...item.menus[k],'Unknown'])list.append(new Option(choice,choice))
     label.append(list)
   }
   if(k==='Brand' && draft){
     label.append(el('div',item.brand_note))
     for(const name of item.menus.Brand.filter(n=>n!==v)){
       const pick=el('button','Use '+name)
       pick.type='button';pick.onclick=()=>{input.value=name}
       label.append(pick)
     }
     fields.prepend(label)
   }
   if(k==='Type' && draft){
     input.addEventListener('input',()=>{
       const name=input.value.trim() || 'Unknown'
       setHeading(name)
       onType?.(name==='Unknown'?item.part:name)
     })
   }
   if(k==='Type' && draft && item.evidence?.Partial){
     const group=el('div'),options=el('div')
     options.setAttribute('role','group')
     options.setAttribute('aria-label','Check garment type')
     const hint=el('small','The upper edge is cropped. Check the type.')
     hint.id='partial'+serial++
     input.setAttribute('aria-describedby',hint.id)
     for(const name of item.menus.Type){
       const pick=action(name,()=>{
         input.value=name
         input.dispatchEvent(new Event('input',{bubbles:true}))
       },'link')
       options.append(pick)
     }
     group.append(label,hint,options)
     fields.append(group)
   }else if(item.alternatives[k] && item.alternatives[k]!==v && !item.retained?.includes(k))label.append(el('div',(v==='Unknown'?'Review · ':'Also possible · ')+item.alternatives[k]))
   if(!label.parentNode)fields.append(label)
 }
 const askPiece=action('Ask Stylist',()=>pieceChat(item,draft,values,photo.src),'outline askPiece')
 askPiece.setAttribute('aria-haspopup','dialog')
 photo.after(askPiece)
 const extras=el('details'),extraFields=el('div')
 extraFields.className='fields'
 for(const label of [...fields.children]){
   if(['Purchased from','Material','Made in','Size','Product code','Season','Style','Fabric','Care'].includes(label.firstChild.textContent))extraFields.append(label)
 }
 if(extraFields.children.length){extras.append(el('summary','More details'),extraFields);editor.append(extras)}
 const more=el('details');more.append(el('summary','Original predictions'),el('p',Object.entries(item.predicted).map(([k,v])=>k+' · '+v).join(' / ')))
 for(const [field,result] of Object.entries(item.evidence||{})){
   if(field==='Partial'){
     more.append(el('p','The garment reaches the top of the photo. Its upper details are hidden.'))
   }else if(field==='Routing'){
     more.append(el('p','The cutout changed the category from '+result.label+'.'))
   }else if(field==='Product'){
     more.append(el('p','The full photo matched '+result.label+'.'))
   }else if(field==='Worn type'){
     more.append(el('p','Outfit classifier suggested '+result.label+'. Initial crop prediction was '+result.original+'.'))
   }else if(field==='Garment type'){
     const note=result.original==='Unknown'?' (the crop was uncertain)':result.original!==result.label?' (crop suggested '+result.original+')':''
     more.append(el('p','Garment type from the full photo \u00b7 '+result.label+note))
   }else if(field==='Footwear'){
     more.append(el('p','Shoe type from the full photo \u00b7 '+result.label+(result.original!==result.label?' (crop suggested '+result.original+')':'')))
   }else if(field==='Segmentation' && (item.evidence.Routing || item.evidence.Product)){
     more.append(el('p','Original detection \u00b7 '+result.label))
   }else{
     more.append(el('p',field+' model \u00b7 '+result.label+(result.accepted?' \u00b7 Above threshold':' \u00b7 Uncertain, check manually')))
   }
 }
 const actions=el('section'),save=el('button',draft?'Save to wardrobe':'Save changes')
 save.className='primary';actions.append(save);editor.append(more,actions)
 const status=el('p');editor.append(status)
 form.onsubmit=async e=>{
   e.preventDefault();save.disabled=true
   try{
    await api((draft?'drafts/':'items/')+item.id+(draft?'?display='+useCutout:''),draft?'POST':'PUT',Object.fromEntries(Object.entries(values).map(([k,v])=>[k,v.value])))
    form.remove();if(!$('reviews').querySelector("form"))$('modal').close()
    if(draft&&!$('modal').open)tab(false)
    else refresh()
   }catch(err){status.textContent=err.message;save.disabled=false}
 }
 function itemAction(title,fn){
  const b=el('button',title);b.type='button';actions.append(b)
  b.onclick=async()=>{try{await fn()}catch(e){status.textContent=e.message}}
 }
 if(draft){
  itemAction('Skip',()=>{
    if(save.disabled)return
    form.remove()
    if(!$('reviews').querySelector('form'))$('modal').close()
  })
 }
 if(!draft){
  itemAction(archived?'Restore':'Archive',async()=>{await api('items/'+item.id+'/archive?archived='+!archived,'PUT');$('modal').close();refresh()})
  if(archived)itemAction('Delete permanently',async()=>{
    if(confirm('Permanently delete this crop and its Photo Lab review?')){
     await api('items/'+item.id,'DELETE');$('modal').close();refresh()
    }
  })
 }
 if(!draft&&!archived){
   itemAction('Wear and cost',()=>{ $('modal').close(); openUsage(item.id) })
 }
 $('reviews').append(form)
}
$('upload').onsubmit=async e=>{
 e.preventDefault()
 const data=new FormData();data.set('photo',$('photo').files[0]);data.set('mode','Auto');data.set('full',$('full').checked)
 $('scan').disabled=true;$('scan').textContent='Scanning clothes and logos…';$('notice').textContent=''
 try{
   const result=await queuedScan(data)
   $('upload').hidden=true;$('title').textContent='Review your scan'
   const names=result.items.map(i=>i.labels.Type==='Unknown'?i.part:i.labels.Type)
   const summary=el('h3')
   function updateSummary(){
     summary.textContent=names.length+' item'+(names.length===1?'':'s')+' detected \u00b7 '+names.join(' + ')
   }
   updateSummary()
   $('reviews').append(summary,el('p','Check the labels and save each piece you want to keep.'))
   result.items.forEach((item,index)=>review(item,true,name=>{
     names[index]=name
     updateSummary()
   }))
 }catch(err){$('notice').textContent=err.message}
 finally{$('scan').disabled=false;$('scan').textContent='Scan locally'}
}
$('modal').oncancel=e=>{if($('scan').disabled)e.preventDefault()}
$('close').onclick=()=>{if(!$('scan').disabled)$('modal').close()}
function openUpload(){
 $('upload').reset();openPanel('Add clothes',true)
}
$('add').onclick=()=>openUpload()
$('sort').onchange=refresh
function tab(value){
 navigate('wardrobe','closet')
 archived=value;$('heading').textContent=value?'Archive':'Wardrobe'
 $('archive').textContent=value?'Back to wardrobe':'Archive'
 $('search').value='';$('filters').firstChild.click()
}
$('archive').onclick=()=>tab(!archived);$('closet').onclick=()=>tab(false)
let timer
$('method').onchange=()=>{
 $('search').placeholder=$('method').value==='search'?'Dark oversized top for college':'Search color, type, fit…'
 refresh()
}
$('search').oninput=()=>{clearTimeout(timer);seq++;timer=setTimeout(refresh,$('method').value==='search'?500:80)}
for(const [title,key] of [['All pieces',''],['Tops','Top'],['Bottoms','Bottom'],['Outerwear','Outerwear'],['Shoes','Shoes'],['Other','Item']]){
 const b=el('button',title);b.onclick=()=>{part=key;for(const btn of $('filters').children)btn.classList.toggle('active',btn===b);refresh()}
 $('filters').append(b)
}



function tagReader(values){
 const panel=el('div'),label=el('label','Scan a clothing tag · optional')
 panel.className='tag-reader'
 const photo=el('input'),output=el('div')
 photo.type='file';photo.accept='image/png,image/jpeg,image/webp'
 label.append(photo);panel.append(label,output)
 photo.onchange=async()=>{
   if(!photo.files.length)return
   const body=new FormData();body.set('photo',photo.files[0])
   output.textContent='Reading label locally…';photo.disabled=true
   try{
     const data=await api('tag','POST',body)
     output.replaceChildren(el('p',data.lines.length?'Check the text. Select suggestions to fill fields, then save changes.':'No text found. Try a close, straight, well-lit photo.'))
     for(const [key,value] of Object.entries(data.suggestions)){
       const b=el('button','Use '+key+' · '+value);b.type='button'
       b.onclick=()=>{values[key].value=value;b.disabled=true;b.textContent='Added '+key+' · '+value}
       output.append(b)
     }
     if(data.lines.length){
       const raw=el('div');raw.className='raw';raw.textContent=data.lines.join('\n')
       output.append(raw,el('p','Copy any missing details manually. Use the receipt for Purchased from.'))
     }
   }catch(e){output.textContent=e.message}
   finally{photo.disabled=false}
 }
 return panel
}

function localTools(item,values){
 const panel=el('div'),actions=el('div'),out=el('div')
 panel.className='local-tools'
 panel.append(el('strong','Local analysis'),el('p','Choose one check at a time. Results are suggestions. Use a clear logo or label to confirm a brand.'),actions,out)
 const controls=[]
 function suggestion(field,value){
   const chip=el('button','Use '+value)
   chip.type='button'
   chip.onclick=()=>{values[field].value=value;chip.textContent='Added · '+value;chip.disabled=true}
   out.append(chip)
 }
 for(const [method,title] of [['logo','Find logos'],['fashion','Check type'],['describe','Describe']]){
   const b=el('button',title)
   b.type='button';controls.push(b);actions.append(b)
   b.onclick=async()=>{
     controls.forEach(c=>c.disabled=true)
     out.textContent='Running locally. This may take a minute…'
     try{
       const data=await api('items/'+item.id+'/inspect/'+method,'POST')
       out.replaceChildren()
       if(data.logos){
         out.append(el('p',data.logos.length?'Possible logo matches · YOLO':'No supported logo detected. This does not rule out a brand.'))
         for(const name of new Set(data.logos.map(x=>x.name)))suggestion('Brand',name)
         out.append(el('p',"Coverage · Adidas SB, Armani, Lacoste, Levi’s, New Balance, Abercrombie, American Eagle, Balenciaga, Birkenstock, Calvin Klein, Gap, Hugo Boss, The North Face, Timberland, Tommy Hilfiger, Under Armour and Zara"))
       }else if(data.categories){
         out.append(el('p','FashionCLIP · 3 closest catalog categories'))
         for(const name of data.categories)suggestion('Type',({Tshirts:'T-shirt',Shirts:'Shirt',Sweatshirts:'Sweatshirt',Kurtas:'Kurta',Jackets:'Jacket',Dresses:'Dress'})[name]||name)
       }else out.append(el('p',data.model+' · '+data.description))
     }catch(err){out.textContent=err.message}
     finally{controls.forEach(c=>c.disabled=false)}
   }
 }
 return panel
}



function lensButton(item){
 const button=action('Find online',()=>openLens(item),'primary lensButton')
 button.setAttribute('aria-haspopup','dialog')
 button.setAttribute('aria-label','Find online · '+garmentName(item))
 button.insertAdjacentHTML('afterbegin','<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>')
 return button
}

function openLens(item){
 if(!window.lensAvailable)return
 const panel=el('dialog'),head=el('section'),title=el('h2','Find online')
 panel.className='lensDialog'
 title.id='lensTitle'
 panel.setAttribute('aria-labelledby',title.id)
 const close=action('×',()=>panel.close())
 close.setAttribute('aria-label','Close search')
 head.append(title,close)
 const source=el('img')
 source.loading='eager'
 source.className='lensPreview'
 source.alt='Original saved photo of '+garmentName(item)
 const note=el('p','Search for similar items with Google Lens. SerpApi will receive this original photo, including any faces and background. A search may use one credit.')
 const controls=el('div'),button=action('Share photo & search',search,'primary')
 const out=el('div')
 controls.className='row'
 controls.append(button,action('Cancel',()=>panel.close()))
 button.disabled=true
 out.setAttribute('role','status')
 out.textContent='Loading photo…'
 source.onload=()=>{button.disabled=false;out.textContent=''}
 source.onerror=()=>{out.textContent='Could not load the original photo. Close and try again.'}
 source.src=item.original||item.image
 panel.append(head,source,el('strong',garmentName(item)),note,controls,out)
 panel.onclose=()=>panel.remove()
 document.body.append(panel)
 panel.showModal()
 async function search(){
   if(button.disabled||!window.lensAvailable)return
   button.disabled=true
   button.textContent='Searching…'
   out.textContent='Looking for similar items…'
   try{
     const data=await api('items/'+item.id+'/lens?consent=true','POST')
     if(!panel.open)return
     controls.remove()
     note.remove()
     source.classList.add('compact')
     out.replaceChildren(el('p',data.matches.length?(data.cached?'Saved matches':'Similar items'):'No matches found. Try a clearer photo.'))
     for(const hit of data.matches){
       const link=el('a')
       link.href=hit.url;link.target='_blank';link.rel='noopener noreferrer'
       link.append(el('strong',hit.title),el('small',[hit.source,hit.price].filter(Boolean).join(' · ')))
       out.append(link)
     }
     out.append(action('Done',()=>panel.close(),'outline'))
     panel.scrollTop=0
     close.focus({preventScroll:true})
   }catch(e){
     out.textContent=e.message
     button.disabled=false
     button.textContent='Share photo & retry'
   }
 }
}

function leaveWardrobe(){
 document.documentElement.hidden=true
 location.replace('/')
}
async function queuedScan(data){
 const task=await api("jobs/scan","POST",data)
 const deadline=Date.now()+900000
 while(Date.now()<deadline){
   await new Promise(resolve=>setTimeout(resolve,450))
   try{
     const response=await api("jobs/"+task.job)
     if(response.state==="done")return response.result
   }catch(e){
     // Reconnect after a server restart without submitting the photo again.
     if(!(e instanceof TypeError))throw e
   }
 }
 throw Error("Scan timed out. Try a smaller photo.")
}


function pieceChat(item,draft,values,src){
 const chat=el('dialog'),header=el('section'),log=el('div'),suggestions=el('div'),form=el('form')
 chat.className='pieceChat'
 chat.setAttribute('aria-label','Style this piece')
 const labels=Object.fromEntries(Object.entries(values).map(([k,v])=>[k,v.value.trim()||'Unknown']))
 const thumb=picture({image:src,labels})
 const heading=el('div')
 heading.append(el('small','STYLING'),el('h3',garmentName({labels:draft?labels:item.labels})))
 header.append(thumb,heading,action('Close',()=>chat.close(),'link'))
 log.className='chatLog'
 log.setAttribute('role','log')
 suggestions.className='chatIdeas'
 const input=el('input'),send=el('button','Send')
 input.required=true
 input.maxLength=240
 input.placeholder='Ask about this piece...'
 input.setAttribute('aria-label','Ask about this piece')
 send.className='primary'
 form.append(input,send)
 chat.append(header,log,suggestions,form)
 document.body.append(chat)
 chat.onclose=()=>chat.remove()
 chat.showModal()
 input.focus()
 let previous=[],context=''
 function choices(prompts){
   suggestions.replaceChildren(...prompts.map(q=>action(q,()=>ask(q),'outline')))
 }
 log.append(el('p','Where are you headed? I can pair this with clothes in your wardrobe.'))
 choices(['What goes with this?', 'For college', 'For dinner'])
 form.onsubmit=e=>{e.preventDefault();ask(input.value.trim())}
 async function ask(question){
   if(!question||send.disabled)return
   const user=el('p',question),reply=el('div')
   user.className='questionBubble'
   log.append(user,reply)
   reply.textContent='Checking your wardrobe...'
   input.value=''
   send.disabled=true
   suggestions.hidden=true
   log.scrollTop=log.scrollHeight
   try{
     const result=await api('stylist/piece','POST',{key:item.id,draft,labels:draft?labels:{},question,previous,context})
     if(!chat.open)return
     context=result.context
     reply.replaceChildren(el('p',result.answer))
     if(result.items.length){
       const pieces=el('div')
       pieces.className='chatPieces'
       for(const row of result.items){
         const cell=el('div')
         cell.append(picture(row),el('small',garmentName(row)))
         pieces.append(cell)
       }
       reply.append(pieces)
       previous=result.items.map(r=>r.id)
     }
     choices(previous.length?['Why these pieces?', 'Another look', 'Start over']:['For college','For dinner','Start over'])
   }catch(e){reply.textContent=e.message}
   finally{
     send.disabled=false
     suggestions.hidden=false
     log.scrollTop=log.scrollHeight
     if(chat.open)input.focus()
   }
 }
}
