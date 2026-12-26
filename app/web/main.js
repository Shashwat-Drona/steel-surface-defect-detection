import {$,esc,toast,notice,pct,label,top,boxes,key,sample,draw,download,imageFrom,preview,fit} from './common.js'
import {setupBatch,showHistory,save,record} from './records.js'
import {stopFeed} from './video.js'

const paths={
 inspect:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6m4-3h10',
 batch:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 video:'M3 5h12v14H3zM15 10l6-4v12l-6-4',
 history:'M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l4 2',
 upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
 download:'M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5',
 save:'M5 3h14v18l-7-5-7 5z',
 image:'M3 4h18v16H3zM3 17l6-6 4 4 3-3 5 5M15 8h1v1h-1z',
 print:'M6 9V3h12v6M6 17H3V9h18v8h-3M6 14h12v7H6z'
}
const icon=name=>`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`
const pages={
 inspect:['Inspect','Surface inspection','Review a steel surface and locate individual defects.'],
 batch:['Batch','Batch inspection','Inspect multiple images at one threshold and compare findings.'],
 motion:['Video','Video inspection','Monitor a live feed or process a recording.'],
 history:['History','Inspection history','Review saved inspections and their defect distribution.']
}
document.querySelectorAll('[data-i]').forEach(i=>i.outerHTML=icon(i.dataset.i))
document.querySelector('nav').innerHTML=Object.entries(pages).map(([id,[name]])=>
 `<button data-page="${id}">${icon(id==='motion'?'video':id)}${name}</button>`).join('')
document.querySelectorAll('[data-page]').forEach(b=>b.onclick=()=>navigate(b.dataset.page))
function navigate(page){
  notice()
  if(page!=='motion')stopFeed()
  for(const id in pages)$(id).hidden=id!==page
  document.querySelectorAll('[data-page]').forEach(b=>b.classList.toggle('active',b.dataset.page===page))
  $('title').className='row'
  $('title').innerHTML=`<div><h1>${pages[page][1]}</h1><p>${pages[page][2]}</p></div>`
  if(page==='inspect'){
    $('title').insertAdjacentHTML('beforeend',`<button class="primary" id="upload">${icon('upload')}Upload image</button>`)
    $('upload').onclick=()=>$('one').click()
    requestAnimationFrame(position)
  }
  if(page==='history')showHistory(review).catch(()=>notice('Local history unavailable. Enable browser storage.'))
}
let current,original,cam,mode='boxes',selection=-1,request=0
let zoom=1,x=0,y=0,drag
const canvas=$('photo'),stage=$('stage')
function position(){
  if(!current||!stage.clientWidth)return
  const scale=Math.min((stage.clientWidth-36)/current.width,(stage.clientHeight-24)/current.height)*zoom
  const w=current.width*scale,h=current.height*scale
  const bound=(n,max)=>Math.min(Math.max(0,max),Math.max(n,-Math.max(0,max)))
  x=bound(x,(w-stage.clientWidth)/2)
  y=bound(y,(h-stage.clientHeight)/2)
  canvas.style.width=w+'px'
  canvas.style.height=h+'px'
  canvas.style.transform=`translate(${x}px,${y}px)`
  $('reset').textContent=zoom*100+'%'
}
new ResizeObserver(position).observe(stage)
$('in').onclick=()=>{zoom=Math.min(4,zoom+.5);position()}
$('out').onclick=()=>{zoom=Math.max(1,zoom-.5);position()}
$('reset').onclick=()=>{zoom=1;x=y=0;position()}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX-x,e.clientY-y]}
canvas.onpointermove=e=>{if(drag){x=e.clientX-drag[0];y=e.clientY-drag[1];position()}}
canvas.onlostpointercapture=()=>drag=null
function paint(){
  if(!current)return
  const detection=mode==='boxes'
  if(detection)draw(canvas,original,current,selection)
  else canvas.getContext('2d').drawImage(mode==='cam'?cam:original,0,0,canvas.width,canvas.height)
  $('guide').dataset.mode=mode
  $('guide').textContent={raw:'Original image · Drag to pan when zoomed',boxes:'YOLOv8n · Numbered detection regions',cam:'Grad-CAM · Brighter areas influenced the image class more'}[mode]
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('chosen',b.dataset.mode===mode))
  document.querySelectorAll('.region').forEach((b,i)=>b.classList.toggle('chosen',selection===i&&detection))
  position()
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;selection=-1;paint()})
function findings(){
  const list=boxes(current)
  $('regions').innerHTML=`<div class="row"><h3>Detected regions (${list.length})</h3><span class="pill">${list.length?'Review required':'No detection'}</span></div>`+
    (list.length?list.map(([x,y,a,b,p,c],i)=>`<button class="region" title="Highlight region ${i+1}"><span class="num">${key(i)}</span><span>${label(current.classes[c])}<em>${Math.round(x)}, ${Math.round(y)} — ${Math.round(a)}, ${Math.round(b)} px</em></span><strong>${pct(p)}</strong></button>`).join(''):
    '<p>No regions met this threshold. A clean surface cannot be confirmed.</p>')
  document.querySelectorAll('.region').forEach((b,i)=>b.onclick=()=>{
    mode='boxes'
    selection=selection===i?-1:i
    paint()
  })
  paint()
}
function busy(value){
  $('loading').hidden=!value
  for(const id of ['save','png','report','threshold','grade'])$(id).disabled=value||!current
}
async function load(file,name,existing){
  const id=++request
  notice()
  busy(true)
  try{
    if(!existing&&!file){
      const response=await fetch(sample(name))
      if(!response.ok)throw Error('Sample unavailable')
      file=await response.blob()
    }
    const r=existing||await record(file,name,+$('threshold').value/100)
    const imgs=await Promise.all([preview(r.file),imageFrom('data:image/jpeg;base64,'+r.cam)])
    if(id!==request)return
    current={...r}
    $('grade').value=r.grade||'Unassessed'
    $('grade').dataset.grade=$('grade').value
    original=imgs[0]
    cam=imgs[1]
    mode='boxes'
    selection=-1
    $('reset').click()
    fit(canvas,r,Math.min(4096,Math.max(1100,r.width,r.height)))
    $('filename').textContent=r.name
    $('dimensions').textContent=`${r.width} × ${r.height} px`
    $('threshold').value=Math.round(r.limit*100)
    $('percent').textContent=$('threshold').value+'%'
    $('catalog').value=r.name
    document.querySelectorAll('#rail button').forEach(b=>b.classList.toggle('chosen',b.dataset.name===r.name))
    const high=Math.max(...r.scores)
    $('summary').innerHTML=`<div class="row"><span class="eyebrow">Image classification</span><small>ResNet18</small></div>
      <div class="row name"><h2>${top(r)}</h2><span class="score">${pct(high)}</span></div>
      <div class="bar"><i style="width:${pct(high)}"></i></div>
      <details><summary>All class scores</summary>${r.classes.map((c,i)=>`<div class="row">${label(c)}<b>${pct(r.scores[i])}</b></div>`).join('')}<p>Scores compare six defect types. The classifier has no clean class.</p></details>`
    findings()
  }catch(e){if(id===request)notice(e.message)}
  finally{if(id===request)busy(false)}
}
function review(r){navigate('inspect');load(null,null,r);scrollTo(0,0)}
$('threshold').oninput=e=>{
  $('percent').textContent=e.target.value+'%'
  if(!current)return
  current.limit=+e.target.value/100
  selection=-1
  mode='boxes'
  findings()
}
$('grade').onchange=e=>{
  current.grade=e.target.value
  e.target.dataset.grade=current.grade
}
$('save').onclick=()=>save([current])
$('png').onclick=()=>canvas.toBlob(blob=>download(blob,'surface-'+mode+'.png'))
$('report').onclick=()=>{
  const r=current,annotated=document.createElement('canvas')
  fit(annotated,r,1000)
  draw(annotated,original,r,-1,true)
  const list=boxes(r)
  $('print').innerHTML=`<h1>Lamina · Surface inspection</h1>
    <p>${esc(r.name)} · ${new Date(r.time).toLocaleString()} · ${r.width} × ${r.height} pixels</p>
    <h2>${top(r)} · ${pct(Math.max(...r.scores))} classifier score</h2>
    <p>Operator severity · ${esc(r.grade||'Unassessed')}</p>
    <img src="${annotated.toDataURL()}"><img src="${cam.src}">
    <p>Left: YOLOv8n region overlay. Right: ResNet18 Grad-CAM for the leading class.</p>
    <h2>${list.length} regions at ${pct(r.limit)} confidence threshold</h2>
    <table><tr><th>Class</th><th>Confidence</th><th>Left, top, right, bottom (px)</th></tr>
    ${list.map(b=>`<tr><td>${label(r.classes[b[5]])}</td><td>${pct(b[4])}</td><td>${b.slice(0,4).map(Math.round).join(', ')}</td></tr>`).join('')}</table>
    <p>Human review required. These models cannot certify a clean surface or assign defect severity.</p>`
  Promise.all([...$('print').querySelectorAll('img')].map(img=>img.decode())).then(()=>window.print())
}
$('one').onchange=e=>{const file=e.target.files[0];if(file)load(file,file.name);e.target.value=''}
for(const id of ['batchLimit','videoLimit']){
  for(const n of [5,10,15,20,25,30,35,40,50,60,70,80,90,95])$(id).add(new Option(n+'%',n/100,false,n===25))
}
setupBatch(review)
navigate('inspect')
busy(true)
async function start(){
  const status=await (await fetch('/api/status')).json()
  if(!status.ready)throw Error('Place classifier.pth and detector.pt in outputs/models, then refresh.')
  $('connection').textContent='Local · '+(status.device==='cpu'?'CPU':'GPU')
  $('connection').classList.add('ready')
  const names=status.samples
  $('catalog').add(new Option('Browse samples ('+names.length+')',''))
  for(const name of names)$('catalog').add(new Option(name,name))
  $('catalog').onchange=e=>{if(e.target.value)load(null,e.target.value)}
  const picks=['scratches_172.jpg','inclusion_188.jpg','patches_106.jpg','crazing_10.jpg','rolled-in_scale_213.jpg','pitted_surface_104.jpg']
  const items=picks.filter(n=>names.includes(n))
  for(const name of items){
    const btn=document.createElement('button')
    btn.dataset.name=name
    btn.innerHTML=`<img alt="" src="${sample(name)}">${label(name.slice(0,name.lastIndexOf('_')))}`
    btn.onclick=()=>load(null,name)
    $('rail').append(btn)
  }
  if(names.length)await load(null,items[0]||names[0])
  else{busy(false);document.querySelector('.library').hidden=true}
}
start().catch(e=>{busy(false);notice(e.message);$('connection').textContent='Unavailable'})
