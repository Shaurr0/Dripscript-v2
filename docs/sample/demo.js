const $=s=>document.querySelector(s)
const colors=['#5888b5','#a5ada9','#262425','#fffdf6','#20272a','#303335','#3464ab','#393f41','#c5aa79','#ffffff']
function draw(i){
 const top=[1,4,6,9].includes(i),shoes=[2,3].includes(i),long=i===1||i===9,bottom=i===8?136:222
 let path,detail
 if(top){
   path=long?'M68 40L32 55 5 184 31 190 48 111 45 207H155L152 111 169 190 195 184 168 55 132 40Z':'M70 40L29 56 3 111 37 126 47 106 44 207H156L153 106 163 126 197 111 171 56 130 40Z'
   detail='<path d="M70 40Q100 85 130 40" stroke-width="6"/><path d="M45 197H155 M32 55L48 111M168 55L152 111"/>'
   if(i===9)detail+='<path fill="#f5f6f2" d="M100 64L82 80 65 43 77 32 100 58 123 32 135 43 118 80Z"/><path d="M100 63V207 M114 91H140V114L127 120 114 114Z"/><path d="M105 88V188" stroke-width="3" stroke-dasharray="3 16"/>'
   if(i===1)detail+='<path d="M8 172L33 178 M192 172L167 178 M45 190H155"/>'
 }else if(shoes){
   path='M20 77Q51 97 87 54L121 85Q135 104 174 103Q196 107 191 132H11Q9 96 20 77Z'
   detail='<path d="M12 119Q158 127 190 117M19 93L42 98 62 120M98 118L129 95M79 69L102 61M88 77L109 68M97 85L116 77" stroke-width="3"/>'
 }else{
   path='M43 19H157L166 89 153 '+bottom+'H111L100 99 89 '+bottom+'H47L34 89Z'
   detail='<path d="M43 32H157M43 37Q53 65 74 38M157 37Q147 65 126 38M99 32V82Q111 77 111 42 M46 '+(bottom-8)+'h43M111 '+(bottom-8)+'h43"/><circle cx="100" cy="26" r="3"/>'
 }
 const group='<path fill="url(#fabric'+i+')" d="'+path+'" stroke="#243e352c"/><g stroke="'+([2,4,5,6,7].includes(i)?'#ffffff50':'#1e383652')+'" fill="none" stroke-width="1.6">'+detail+'</g>'
 return '<svg aria-hidden="true" viewBox="0 0 200 240"><defs><linearGradient id="fabric'+i+'"><stop stop-color="'+colors[i]+'"/><stop offset=".3" stop-color="'+colors[i]+'"/><stop offset=".52" stop-color="'+colors[i]+'" stop-opacity=".88"/><stop offset=".78" stop-color="'+colors[i]+'"/></linearGradient></defs>'+(shoes?'<g transform="translate(20 -3) scale(.85)">'+group+'</g><g transform="translate(1 48) scale(.89)">'+group+'</g>':group)+'</svg>'
}
let occasion='College',index=0
const pins=new Set()
for(const k in catalog.ranks){
 const b=document.createElement('button')
 b.textContent=k
 b.onclick=()=>{occasion=k;index=0;render()}
 $('nav').append(b)
}
function render(){
 const list=catalog.ranks[occasion].filter(r=>[...pins].every(id=>r.items.includes(id)))
 const look=list[index%list.length]
 document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',b.textContent===occasion))
 $('#position').textContent='Look '+(list.indexOf(look)+1)+' of '+list.length
 $('#pieces').innerHTML=look.items.map(id=>'<figure>'+draw(id)+'<figcaption>'+catalog.names[id]+'</figcaption><button aria-label="Keep '+catalog.names[id]+'" aria-pressed="'+pins.has(id)+'" data-id="'+id+'">'+(pins.has(id)?'Kept':'Keep')+'</button></figure>').join('')
 for(const b of document.querySelectorAll('figure button')){
   const id=Number(b.dataset.id)
   if(!pins.has(id)&&pins.size===2)b.disabled=true
   b.onclick=()=>{
     if(pins.has(id))pins.delete(id);else pins.add(id)
     index=catalog.ranks[occasion].filter(r=>[...pins].every(n=>r.items.includes(n))).indexOf(look)
     render()
     $('[data-id="'+id+'"]').focus({preventScroll:true})
   }
 }
 $('#score').textContent=look.score.toFixed(1)
 $('#factors').innerHTML=look.reasons.map(([name,n,max,why])=>'<details><summary><div class="row"><span>'+name+'</span><span>'+n+' / '+max+'</span></div><div class="track"><div class="bar" style="width:'+100*n/max+'%"></div></div></summary><p>'+why+'</p></details>').join('')
}
$('#next').onclick=()=>{index++;render()}
$('#reset').onclick=()=>{pins.clear();index=0;occasion='College';render()}
render()
