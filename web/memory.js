let memoryRequest=0
function clearAnswer(){
  turn++
  $('response').replaceChildren()
  $('ask').reset()
  $('ask').querySelector('button').disabled=false
}
async function loadMemory(fill=true,method='GET',votes=false){
  const id=++memoryRequest,demo=$('source').value==='demo'
  const data=method==='PUT'?{prefer:$('prefer').value,avoid:$('avoid').value,
    occasion:$('occasion').value,weather:$('climateDefault').value}:undefined
  if(fill){
    $('remember').disabled=true
    $('memoryState').textContent='Loading preferences…'
    $('conversations').replaceChildren()
  }
  try{
    const result=await api('memory?demo='+demo+'&votes='+votes,method,data)
    if(id!==memoryRequest)return
    const collection=demo?'Demo wardrobe':'My wardrobe'
    $('memoryState').textContent=collection+(result.enabled?' · Memory on · '+result.recent+' recent pairs':' · Memory off')
    $('remember').textContent=result.enabled?'Save preferences':'Save and enable memory'
    $('forget').disabled=!result.enabled
    if(fill){
      $('prefer').value=result.profile?.prefer||''
      $('avoid').value=result.profile?.avoid||''
      $('occasion').value=result.profile?.occasion||'Auto'
      $('climateDefault').value=result.profile?.weather||'Auto'
    }
    $('conversations').replaceChildren()
    for(const entry of (result.turns||[]).slice().reverse()){
      const row=el('details')
      row.append(el('summary',entry.question),el('p',entry.answer))
      entry.sources.forEach((key,i)=>{
        const a=el('a','['+(i+1)+'] ')
        a.href=demo?'/api/demo/'+encodeURIComponent(key):'/api/items/'+encodeURIComponent(key)+'/image'
        a.target='_blank';a.rel='noopener noreferrer'
        row.append(a)
      })
      $('conversations').append(row)
    }
    if(method!=='GET'){
      clearAnswer()
      generate()
    }
  }catch(e){if(id===memoryRequest)$('memoryState').textContent=e.message}
  finally{if(id===memoryRequest)$('remember').disabled=false}
}
$('source').addEventListener('change',()=>{
  $('profile').reset()
  clearAnswer()
  loadMemory()
})
$('profile').onsubmit=e=>{e.preventDefault();loadMemory(true,'PUT')}
for(const name of ['forget','resetTaste']){
  $(name).onclick=()=>{
    const all=name==='resetTaste'
    if(confirm('Forget preferences, recent looks, blind comparisons and chats'+(all?' and delete all outfit ratings':'')+' in this collection?')){
      loadMemory(true,'DELETE',all)
    }
  }
}
loadMemory()
