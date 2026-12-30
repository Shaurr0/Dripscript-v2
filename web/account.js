(() => {
 const events=new BroadcastChannel('dripscript-session')
 events.onmessage=leaveWardrobe
 const settings=$('settings')
 let name
 async function check(){
   const user=await api('me')
   if(name && user.name!==name){leaveWardrobe();return}
   name=user.name
   window.lensAvailable=user.lens
   document.body.classList.toggle('canSearchOnline',Boolean(user.lens))
   $('logout').textContent='Sign out · '+name
   $('sessionInfo').textContent=name+' · '+user.sessions+' active session'+(user.sessions===1?'':'s')+
     (user.recovery?' · Recovery code set':' · No recovery code yet')
 }
 function verify(){
   check().catch(()=>{$('logout').textContent='Sign out · Connection lost'})
 }
 verify()
 window.addEventListener('pageshow',e=>{if(e.persisted)leaveWardrobe()})
 document.addEventListener('visibilitychange',()=>{if(!document.hidden)verify()})
 setInterval(()=>{if(!document.hidden)verify()},60000)
 function signedOut(){
   events.postMessage('signed-out')
   leaveWardrobe()
 }
 $('logout').onclick=async()=>{
   try{await api('logout','POST');signedOut()}
   catch{window.alert('Could not confirm sign out. Check the connection and try again.')}
 }
 function clear(){
   $('savedCode').hidden=true
   $('recoveryCode').value=$('current').value=$('replacement').value=$('securityStatus').textContent=''
   const op=$('operation').value
   $('newRow').hidden=$('replacement').disabled=op!=='password'
   $('consequence').textContent={
     code:'This replaces any previous code. Save it to reset your password if you forget it.',
     password:'Use at least 12 characters. You will be signed out everywhere. Create a new recovery code after signing back in.',
     revoke:'Only this browser will stay signed in.'
   }[op]
 }
 $('operation').onchange=clear
 $('account').onclick=()=>{
   verify()
   $('security').reset()
   clear()
   settings.showModal()
 }
 settings.onclose=clear
 settings.oncancel=e=>{if($('apply').disabled)e.preventDefault()}
 $('dismiss').onclick=()=>settings.close()
 $('security').onsubmit=async e=>{
   e.preventDefault()
   const action=$('operation').value
   const body={action,current:$('current').value}
   if(action==='password')body.new_password=$('replacement').value
   $('apply').disabled=$('dismiss').disabled=$('operation').disabled=true
   clear()
   try{
     const result=await api('security','POST',body)
     if(action==='password'){signedOut();return}
     if(action==='code'){
       $('savedCode').hidden=false
       $('recoveryCode').value=result.code
       $('recoveryCode').select()
     }else $('securityStatus').textContent='Signed out all other sessions.'
     verify()
   }catch(err){$('securityStatus').textContent=err.message}
   finally{$('apply').disabled=$('dismiss').disabled=$('operation').disabled=false}
 }
})()
