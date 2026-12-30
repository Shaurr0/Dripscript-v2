const field=id=>document.getElementById(id)
const pilot=document.documentElement.dataset.pilot==='1'
const setup=pilot?'':new URLSearchParams(location.hash.slice(1)).get('setup')||''
if(setup)history.replaceState(null,'','/')
let action=setup?'setup':'login'
function show(){
 const create=action!=='login'
 const recovery=action==='recover'
 field('title').textContent=setup?'Private setup':recovery?'Reset password':create?'Create account':'Sign in'
 const invite=pilot&&action==='register'
 field('codeTitle').textContent=invite?'One-time invitation code':'One-time recovery code'
 field('codeRow').hidden=field('code').disabled=!(recovery||invite)
 field('code').required=recovery||invite
 field('recover').hidden=create
 field('passwordTitle').textContent=recovery?'New password':'Password'
 field('notice').textContent=''
 field('password').value=field('code').value=''
 field('intro').textContent=recovery?'Enter the code you saved in Account settings. Resetting signs you out everywhere and uses the code once.':'Your clothes, references and feedback belong to your account.'
 field('password').autocomplete=create?'new-password':'current-password'
 field('submit').textContent=setup?'Create owner account':field('title').textContent
 field('switch').textContent=create?'Sign in':'Create account'
 field('switch').hidden=!!setup
 if(pilot&&!recovery)field('intro').textContent='Private study · Use your own garment photos. Avoid faces and identifying details. Online photo lookup is off.'
 if(setup)field('intro').textContent='This account will own the existing local wardrobe. Other accounts start empty.'
}
show()
field('recover').onclick=()=>{action='recover';show()}
field('switch').onclick=()=>{action=action==='login'?'register':'login';show()}
field('auth').onsubmit=async e=>{
 e.preventDefault()
 field('submit').disabled=true
 try{
  const r=await fetch('/auth/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
   name:field('name').value,password:field('password').value,setup,code:field('code').value})})
  if(r.ok){
   new BroadcastChannel('dripscript-session').postMessage('signed-in')
   location.replace('/');return
  }
  const msg=await r.json().catch(()=>({}))
  field('notice').textContent=r.status===429?'Too many attempts. Wait one minute.':typeof msg.detail==='string'?msg.detail:'Check your username and password.'
 }catch{field('notice').textContent='Could not reach the server.'}
 finally{field('submit').disabled=false}
}
