// The personal collection is always the default. Demo mode is explicit and tab-local.
const home = {demo:false, ai:true, picks:[], index:0, version:0, swapping:0}
function action(text,fn,cls=''){
  const b=el('button',text)
  b.type='button'; b.className=cls; b.onclick=fn
  return b
}
function navigate(id,tab){
  for(const page of document.querySelectorAll('main')) page.hidden=page.id!==id
  for(const link of document.querySelectorAll('header nav button')){
    link.classList.toggle('active',link.id===tab)
    if(link.id===tab)link.setAttribute('aria-current','page')
    else link.removeAttribute('aria-current')
  }
  document.title='DripScript · '+$(tab).textContent
  window.scrollTo(0,0)
}
function garmentName(item){
  return [item.labels.Color,item.labels.Type].filter(t=>t&&t!=='Unknown').join(' ')||item.part
}
function outfitName(items){
  const colors=[...new Set(items.slice(0,2).map(i=>i.labels.Color).filter(c=>c&&c!=='Unknown'))]
  return colors.length===2?colors[0]+' & '+colors[1].toLowerCase():garmentName(items[0])+' + '+garmentName(items[1])
}
function fullLookName(items){
  return items.map(garmentName).join(' + ')
}
function missingShoeMessage(img){
  return img.classList.contains('unavailable')?'Shoes included. Photo unavailable.':'Shoes included. Photo too small to preview.'
}
function describeLook(cover,items,previous=[]){
  const heading=cover.querySelector('h1')
  const shoeLine=cover.querySelector('.shoeLine')
  heading.replaceChildren()
  shoeLine.replaceChildren()
  items.forEach((item,i)=>{
    const piece=el('span',garmentName(item))
    if(previous.length && previous[i]!==item.id)piece.className='changedPiece'
    if(i===2){
      piece.textContent=piece.textContent.replace(/\b[A-Z](?=[a-z])/g,c=>c.toLowerCase())
      const missing=cover.querySelector('.shoes.tiny')
      if(missing)shoeLine.textContent=missingShoeMessage(missing)
      else shoeLine.append('With ',piece)
    }
    else{
      if(i)heading.append(' + ')
      heading.append(piece)
    }
  })
}
function pairingReason(items){
  const [a,b]=items.map(i=>i.labels)
  const colors=[a.Color,b.Color].filter(c=>c && c!=='Unknown')
  if(colors.length===2 && colors[0]===colors[1])return 'Both pieces share the same color, so the textures stand out.'
  if(a.Pattern==='Solid' && b.Pattern && !['Solid','Unknown'].includes(b.Pattern))return 'The solid top keeps the focus on the pattern below.'
  if(b.Pattern==='Solid' && a.Pattern && !['Solid','Unknown'].includes(a.Pattern))return 'The plain bottoms give the patterned top room to stand out.'
  if(colors.length===2 && colors.some(c=>['Black','Grey','White','Beige','Navy','Cream'].includes(c)))
    return 'A neutral base makes '+colors.join(' and ').toLowerCase()+' easy to wear together.'
  if(a.Pattern==='Solid' && b.Pattern==='Solid')return 'Two solid pieces keep the look simple and easy to layer.'
  return 'This combines your '+garmentName(items[0])+' and '+garmentName(items[1])+' from the available matches.'
}

// Check a tiny alpha map once per source. Cache only the verdict and visible bounds.
const quality=new Map()
function inspectCutout(img,shoe){
  if(Math.max(img.naturalWidth,img.naturalHeight)<160)return null
  const canvas=document.createElement('canvas')
  canvas.width=canvas.height=48
  const ctx=canvas.getContext('2d',{willReadFrequently:true})
  ctx.drawImage(img,0,0,48,48)
  const data=ctx.getImageData(0,0,48,48).data
  const mask=Uint8Array.from({length:2304},(_,i)=>Number(data[i*4+3]>128))
  const total=mask.reduce((n,x)=>n+x,0)
  if(total<220 || total>2280)return null
  // Long straight boundaries often indicate a crop through the garment.
  if(!shoe && [0,2256].some(i=>mask.slice(i,i+48).reduce((n,x)=>n+x,0)>39))return null
  let left=47,right=0,top=47,bottom=0
  for(let i=0;i<mask.length;i++){
    if(!mask[i])continue
    const x=i%48,y=Math.floor(i/48)
    left=Math.min(left,x);right=Math.max(right,x)
    top=Math.min(top,y);bottom=Math.max(bottom,y)
  }
  const areas=[]
  for(let i=0;i<mask.length;i++){
    if(!mask[i])continue
    const stack=[i]
    mask[i]=0
    let area=0
    while(stack.length){
      const j=stack.pop()
      area++
      for(const k of [j-48,j+48,j%48?j-1:-1,j%48<47?j+1:-1]){
        if(mask[k]){mask[k]=0;stack.push(k)}
      }
    }
    areas.push(area)
  }
  areas.sort((a,b)=>b-a)
  if(areas.slice(shoe?2:1).reduce((n,x)=>n+x,0)>total*.035)return null
  const margins=[top,47-right,47-bottom,left].map(n=>Math.max(0,n-1)*100/48+'%')
  return 'inset('+margins.join(' ')+')'
}
// Original product photos sometimes have an opaque white studio background.
// Check just the perimeter. Keep textured photos and uncertain edges framed.
function whiteBackdrop(img){
  const sample=document.createElement('canvas')
  sample.width=sample.height=32
  const ctx=sample.getContext('2d')
  ctx.drawImage(img,0,0,32,32)
  const pixels=ctx.getImageData(0,0,32,32).data
  let white=0,whiteCorners=0
  for(let y=0;y<32;y++)for(let x=0;x<32;x++){
    if(x && y && x<31 && y<31)continue
    const offset=4*(y*32+x)
    if(Math.min(pixels[offset],pixels[offset+1],pixels[offset+2],pixels[offset+3])>=248){
      white++
      if((x===0 || x===31) && (y===0 || y===31))whiteCorners++
    }
  }
  return white>=110 || (whiteCorners===4 && white>=90)
}
function garmentImage(item,index){
  const demo=/^demo-[0-9]+$/.test(item.id)&&item.image.startsWith('/api/demo/')
  const img=el('img')
  img.loading='lazy'
  img.alt=garmentName(item)+(demo?' (illustration)':'')
  const original=demo?item.image:item.original||item.image
  const cut=!demo && item.image.includes('display=true')
  const fallback=()=>{
    img.classList.add('uncut','needsPhoto')
    if(original && img.getAttribute('src')!==original)img.src=original
    else if(!img.naturalWidth){
      img.classList.add('unavailable','tiny')
      img.alt=garmentName(item)+' unavailable'
    }
  }
  img.onerror=fallback
  img.onload=()=>{
    if(img.getAttribute('src').startsWith('/web/demo-'))return
    if(cut && img.getAttribute('src')===item.image){
      if(!quality.has(item.image)){
        if(quality.size>=256)quality.clear()
        try{quality.set(item.image,inspectCutout(img,index===2))}
        catch{quality.set(item.image,null)}
      }
      const bounds=quality.get(item.image)
      if(!bounds){
        fallback()
        if(original!==item.image)return
      }else img.style.setProperty('object-view-box',bounds)
    }
    if(Math.max(img.naturalWidth,img.naturalHeight)<160){
      img.classList.add('tiny','needsPhoto')
    }else if(img.classList.contains('uncut')){
      const key='studio:'+img.src
      if(!quality.has(key)){
        if(quality.size>=256)quality.clear()
        try{quality.set(key,whiteBackdrop(img))}catch{quality.set(key,false)}
      }
      if(quality.get(key))img.classList.add('studio')
    }
  }
  if(!demo && !cut)img.classList.add('uncut')
  img.src=demo?'/web/'+item.id+'.svg':item.image
  return img
}
function composition(items){
  const board=el('div'), clothes=el('div')
  board.className='ensemble';clothes.className='clothes'
  items.forEach((item,index)=>{
    const img=garmentImage(item,index)
    img.classList.add(['top','bottom','shoes'][index])
    clothes.append(img)
  })
  board.append(clothes)
  return board
}
function compactLabels(board,items){
  const list=el('div')
  list.className='compactLabels'
  list.setAttribute('aria-hidden','true')
  for(const item of items)list.append(el('strong',garmentName(item)))
  board.querySelector('.compactLabels')?.remove()
  board.append(list)
}
function info(title,...nodes){
  $('infoTitle').textContent=title
  $('bodyInfo').replaceChildren(...nodes)
  $('info').showModal()
}
$('dismissInfo').onclick=()=>$('info').close()
function missingPieces(missing,needsReview){
  const welcome=$('welcome').content.cloneNode(true)
  const top=missing.includes('Top'), bottom=missing.includes('Bottom')
  const start=welcome.querySelector('.start')
  start.textContent='＋ Add clothes'
  start.onclick=openUpload
  start.after(action('Review wardrobe',()=>tab(false),'link'))
  welcome.querySelector('.addTop').onclick=openUpload
  welcome.querySelector('.addBottom').onclick=openUpload
  welcome.querySelector('.guide').textContent=(top&&bottom?'Add a top and a bottom':top?'Add a top':'Add a bottom')+' to get your first suggestion. Shoes are optional.'
  if(needsReview){
    welcome.querySelector('h1').textContent='Review your clothes'
    welcome.querySelector('.guide').textContent='An older scan has conflicting labels. Check the flagged items in Wardrobe or add a new photo with the full garment in view.'
  }
  welcome.querySelector('.demo').onclick=()=>loadToday(true)
  $('stage').replaceChildren(welcome)
}
function homeMessage(message,...buttons){
  $('stage').replaceChildren()
  const block=el('div')
  block.className='empty'
  block.append(el('h2',message),...buttons)
  $('stage').append(block)
}
async function loadToday(demo=false,ai=true){
  const version=++home.version
  const preview=ai && !demo
  home.demo=demo;home.ai=ai;home.index=0;home.picks=[]
  navigate('home','today')
  $('stage').replaceChildren()
  $('todayStatus').textContent='Finding matches in '+(demo?'the demo':'your wardrobe')+'…'
  try{
    const result=await api('outfits','POST',{demo,ai:ai && !preview})
    if(version!==home.version)return
    home.picks=result.outfits
    home.weather=result.weather
    if(!home.picks.length){
      if(!demo && result.missing.some(x=>['Top','Bottom'].includes(x)))missingPieces(result.missing,result.needsReview)
      else homeMessage('No available matches',action('Review preferences',()=>$('looks').click(),'link'))
      return
    }
    home.ai=ai && !preview
    drawToday()
    if(preview){
      $('todayStatus').textContent=''
      const cover=$('stage').firstElementChild
      const label=cover.querySelector('.kicker span')
      label.textContent=''
      // Keep the preview stable once someone interacts with the outfit.
      const touched=()=>{if(home.version===version)home.version++}
      cover.addEventListener('click',touched,{once:true,capture:true})
      try{
        const ranked=await api('outfits','POST',{demo:false,ai:true})
        if(home.version!==version || $('home').hidden || document.querySelector('dialog[open]') || !ranked.outfits.length ||
           !cover.isConnected || window.scrollY>20 || $('stage').contains(document.activeElement))return
        const first=home.picks[0]
        const match=ranked.outfits.find(x=>x.ids.join()===first.ids.join())
        if(match)Object.assign(first,match)
        home.picks=[first,...ranked.outfits.filter(x=>x!==match)]
        home.ai=true
        drawToday()
        $('stage').querySelector('.cover').classList.add('settled')
      }catch{label.textContent='Your outfit · Rules only'}
    }
  }catch(err){
    if(version!==home.version)return
    const retry=action('Retry',()=>loadToday(demo,ai),'primary')
    homeMessage(err.message,retry,...(ai?[action('Use rules only',()=>loadToday(demo,false),'link')]:[]))
  }finally{if(version===home.version)$('todayStatus').textContent=''}
}
function drawToday(previousIds=[]){
  const look=home.picks[home.index]
  const view=$('cover').content.cloneNode(true)
  const find=q=>view.querySelector(q)
  const board=composition(look.items)
  board.querySelectorAll('img').forEach(img=>img.loading='eager')
  compactLabels(board,look.items)
  find('.composition').append(board)
  describeLook(find('.cover'),look.items,previousIds)
  if(previousIds.length){
    board.querySelectorAll('.clothes img').forEach((img,i)=>{
      img.classList.toggle('unchanged',previousIds[i]===look.items[i].id)
    })
  }
  const previous=find('.previous')
  previous.hidden=home.picks.length<2
  function move(step){
    home.index=(home.index+step+home.picks.length)%home.picks.length
    drawToday(look.ids)
    $('stage').querySelector(step<0?'.previous':'.another').focus({preventScroll:true})
  }
  previous.onclick=()=>move(-1)
  find('.kicker span').textContent=home.demo?'Illustrated demo':home.ai?'':'Rules only'
  find('.collection').hidden=!home.demo
  find('.collection').onclick=()=>loadToday()
  find('.context span').textContent=home.weather+' weather'
  const another=find('.another')
  if(home.picks.length===1)another.textContent='Ask the stylist'
  another.onclick=()=>{
    if(home.picks.length===1){
      if($('source').value!==(home.demo?'demo':'mine')){
        $('source').value=home.demo?'demo':'mine';clearAnswer();loadMemory()
      }
      $('looks').click();return
    }
    move(1)
  }
  find('.why').onclick=()=>{
    const details=el('details')
    details.append(el('summary','How the score was calculated'),el('p','Pairing score '+look.score.toFixed(1)+' / 100 within this wardrobe.'))
    for(const d of look.breakdown)details.append(el('strong',d.title+' · '+d.points+' / '+d.max),el('p',d.reason))
    info('Why these pieces?',el('p',pairingReason(look.items)),details)
  }
  const votes=find('.votes'),demo=home.demo,note=el('small')
  note.setAttribute('role','status')
  for(const [label,value] of [['Like',1],['Dislike',-1]]){
    const b=action(label,async()=>{
      const buttons=votes.querySelectorAll('button')
      buttons.forEach(x=>x.disabled=true)
      try{
        const result=await api('outfits/vote','POST',{demo,ids:look.ids,value:look.vote===value?0:value})
        look.vote=result.vote
        buttons.forEach(x=>x.setAttribute('aria-pressed',String(+x.value===look.vote)))
        note.textContent=look.vote?'Saved':'Removed'
        resetRound()
      }catch(e){note.textContent=e.message}
      finally{buttons.forEach(x=>x.disabled=false)}
    })
    b.prepend(find('.voteIcon').content.cloneNode(true))
    b.value=value;b.setAttribute('aria-pressed',String(look.vote===value));votes.append(b)
  }
  votes.after(note)
  look.items.forEach((item,i)=>{
    const block=el('div')
    const swap=action('',()=>openSwap(look,i),'swapPiece')
    swap.append(el('span','Swap'),find('.swapIcon').content.cloneNode(true))
    block.append(swap)
    updateSwap(block,item,i,board.querySelector('.clothes').children[i])
    find('.band').append(block)
  })
  const more=el('div')
  more.className='moreLooks'
  more.append(el('h2','More looks'))
  const seen=new Set([JSON.stringify(look.ids)])
  for(const [index,choice] of home.picks.entries()){
    const key=JSON.stringify(choice.ids)
    if(seen.has(key))continue
    seen.add(key)
    const preview=action('',()=>{
      home.index=index
      drawToday(look.ids)
      window.scrollTo(0,0)
      $('stage').querySelector('.another').focus({preventScroll:true})
    },'lookPreview')
    const pieces=el('span')
    pieces.className='lookPieces'
    pieces.append(...composition(choice.items).querySelectorAll('img'))
    preview.append(pieces,el('span',fullLookName(choice.items)))
    more.append(preview)
    if(seen.size===4)break
  }
  if(seen.size>1)view.append(more)
  $('stage').replaceChildren(view)
  $('lookAnnouncement').textContent=fullLookName(look.items)
}
function updateSwap(block,item,index,heroImage){
  const slot=['Top','Bottom','Shoes'][index]
  const button=block.querySelector('.swapPiece')
  const name=garmentName(item)
  const thumb=garmentImage(item,index)
  thumb.loading='eager'
  thumb.alt=''
  const label=el('span')
  label.className='pieceLabel'
  label.append(el('small',slot),el('strong',name))
  button.querySelectorAll('img,.pieceLabel,.photoMissing').forEach(node=>node.remove())
  const icon=el('span')
  icon.className='photoMissing'
  icon.append($('cover').content.querySelector('.cameraIcon').content.cloneNode(true))
  button.prepend(thumb,icon,label)
  button.setAttribute('aria-label','Swap '+name)
  block.querySelector('.rescan')?.remove()
  block.classList.remove('lowQuality')
  // Wait for the hero's own fallback decision. A delayed load from a previous
  // preview must never change the active swap or its photo action.
  function checkPhoto(){
    if(!heroImage.isConnected || !heroImage.classList.contains('needsPhoto'))return
    if(index===2 && heroImage.classList.contains('tiny')){
      const line=heroImage.closest('.cover').querySelector('.shoeLine')
      line.textContent=missingShoeMessage(heroImage)
    }
    if(block.querySelector('.rescan'))return
    const demo=home.demo
    const repair=action(demo?'Retry images':'Add clearer photo',()=>{
      if(demo){drawToday();return}
      openUpload()
      $('title').textContent='Scan again: '+name
      $('notice').textContent='Keep the whole piece in frame. Saving a new photo adds a separate item. You can archive the old one in Wardrobe.'
    },'rescan link')
    repair.setAttribute('aria-label',repair.textContent+' for '+name)
    block.classList.add('lowQuality')
    block.append(repair)
  }
  heroImage.addEventListener('load',checkPhoto)
  heroImage.addEventListener('error',checkPhoto)
}
function replacePreview(items,index){
  const stage=$('stage')
  const prev=stage.querySelector('.clothes').children[index]
  const next=garmentImage(items[index],index)
  next.loading='eager'
  next.classList.add(['top','bottom','shoes'][index],'replace')
  prev.replaceWith(next)
  compactLabels(next.closest('.ensemble'),items)
  updateSwap(stage.querySelector('.band').children[index],items[index],index,next)
  describeLook(stage.querySelector('.cover'),items)
}
async function openSwap(look,index){
  const id=++home.swapping
  const other=look.items.filter((_,i)=>i!==index).map(garmentName)
  $('swapTitle').textContent='Swap '+['top','bottom','shoes'][index]
  $('swapStatus').textContent='Ranking alternatives…'
  $('options').replaceChildren()
  $('usePiece').disabled=true;$('usePiece').textContent='Use selection'
  $('swap').showModal()
  let selected=look
  function pick(choice){
    selected=choice
    replacePreview(choice.items,index)
    for(const b of $('options').children)b.setAttribute('aria-pressed',String(b.dataset.key===choice.ids[index]))
    $('usePiece').disabled=choice===look
    $('usePiece').textContent='Use '+garmentName(choice.items[index])
  }
  $('swap').onclose=()=>{
    home.swapping++
    $('options').replaceChildren()
    if(selected!==look && home.picks[home.index] && $('stage').querySelector('.clothes'))replacePreview(home.picks[home.index].items,index)
  }
  $('usePiece').onclick=()=>{
    home.picks[home.index]=selected
    home.picks=home.picks.filter((x,i)=>i===home.index||x.ids.join(':')!==selected.ids.join(':'))
    home.index=home.picks.indexOf(selected)
    selected=look
    $('swap').close()
    drawToday(look.ids)
    $('stage').querySelectorAll('.swapPiece')[index].focus({preventScroll:true})
  }
  try{
    const result=await api('outfits/swap','POST',{ids:look.ids,index,demo:home.demo,ai:home.ai})
    if(id!==home.swapping)return
    $('swapStatus').textContent=result.outfits.length?'Keeping '+other.join(' and ')+'.':'No other matching piece. Your outfit is unchanged.'
    for(const choice of [look,...result.outfits]){
      const item=choice.items[index],button=action('',()=>pick(choice),'card')
      button.dataset.key=item.id
      button.append(garmentImage(item,index),el('strong',garmentName(item)+(choice===look?' · Current':'')))
      $('options').append(button)
    }
    $('options').firstElementChild.setAttribute('aria-pressed','true')
    $('usePiece').textContent='Use '+garmentName(look.items[index])
  }catch(err){if(id===home.swapping)$('swapStatus').textContent=err.message}
}
$('cancelSwap').onclick=()=>$('swap').close()
$('today').onclick=$('brand').onclick=()=>loadToday()
$('find').onclick=()=>{tab(false);$('search').focus()}
loadToday()
