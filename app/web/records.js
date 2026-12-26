import {$,esc,pct,top,boxes,label,analyze,preview,fit,jpeg,notice,toast,csv} from './common.js'

// Keep originals and scores in the local browser only when the operator saves a record.
const database=new Promise((resolve,reject)=>{
  const req=indexedDB.open('lamina',1)
  req.onupgradeneeded=()=>req.result.createObjectStore('inspections',{keyPath:'id'})
  req.onsuccess=()=>resolve(req.result)
  req.onerror=()=>reject(req.error)
})
async function transact(fn){
  const db=await database
  return new Promise((resolve,reject)=>{
    const txn=db.transaction('inspections','readwrite')
    const req=fn(txn.objectStore('inspections'))
    txn.oncomplete=()=>resolve(req?.result)
    txn.onabort=()=>reject(txn.error)
  })
}
export async function save(records){
  try{
    await transact(store=>records.forEach(r=>store.put({...r,saved:new Date().toISOString()})))
    toast('Saved to this browser’s inspection history')
    return true
  }catch{notice('Could not save. Check browser storage and available space.');return false}
}
export async function record(file,name,limit){
  const result=await analyze(file)
  const image=await preview(file)
  const thumb=document.createElement('canvas')
  fit(thumb,result,80)
  thumb.getContext('2d').drawImage(image,0,0,thumb.width,thumb.height)
  return {...result,file,name,limit,id:crypto.randomUUID(),time:new Date().toISOString(),thumb:thumb.toDataURL('image/jpeg')}
}
let batch=[],history=[],files=[],cancel=false,running=false
const valid=list=>list.filter(r=>!r.error)
function exportRows(list){
  const rows=[['File','Inspected UTC','Image class','Class score','Threshold','Region count','Detections (class, score, x1, y1, x2, y2)','Operator severity','Error']]
  for(const r of list){
    if(r.error){rows.push([r.name,'','','','','','','',r.error]);continue}
    const regions=boxes(r)
    rows.push([r.name,r.time,top(r),Math.max(...r.scores),r.limit,regions.length,
      JSON.stringify(regions.map(([x,y,a,b,p,c])=>[r.classes[c],p,x,y,a,b])), r.grade||'Unassessed',''])
  }
  csv(rows,'surface-inspections')
}
function render(id,list,open){
  const isBatch=id==='batchResult'
  const data=valid(list)
  const found=data.filter(r=>boxes(r).length).length
  const counts={}
  for(const r of data)for(const b of boxes(r)){
    const name=label(r.classes[b[5]])
    counts[name]=(counts[name]||0)+1
  }
  if(!list.length){
    $(id).innerHTML=isBatch?'':'<div class="panel empty"><h2>No matching inspections</h2><p>Save a single image or batch here. Records stay in this browser on this device.</p></div>'
    return
  }
  const stats=[['Images inspected',data.length],['With detections',found],['No detections',data.length-found]]
  const chart=Object.entries(counts).sort((a,b)=>b[1]-a[1]).map(([k,n])=>
    `<span>${esc(k)}</span><div class="bar"><i style="width:${n/Math.max(...Object.values(counts))*100}%"></i></div><b>${n}</b>`).join('')
  $(id).innerHTML=`<div class="stats">${stats.map(([k,v])=>`<div class="panel pad"><small>${k}</small><b>${v}</b></div>`).join('')}</div>
    ${chart?`<div class="panel pad"><h2>Regions by defect class</h2><div class="chart">${chart}</div></div>`:''}
    <div class="row tools"><h2>${list.length} records</h2>${isBatch?'<div class="actions"><button id="exportBatch">Export CSV</button><button class="primary" id="saveBatch">Save batch</button></div>':'<small>Stored in this browser</small>'}</div>
    <div class="panel list"><table><thead><tr><th>Image</th><th>Inspected</th><th>Image class</th><th>Regions</th><th>Threshold</th><th>Actions</th></tr></thead>
    <tbody>${list.map((r,i)=>r.error?`<tr><td>${esc(r.name)}</td><td colspan="5">${esc(r.error)}</td></tr>`:
      `<tr><td><img alt="" src="${r.thumb}">${esc(r.name)}</td><td>${new Date(r.time).toLocaleString()}</td><td>${esc(top(r))} · ${pct(Math.max(...r.scores))}</td><td>${boxes(r).length}</td><td>${Math.round(r.limit*100)}%</td>
      <td><button data-open="${i}">Review</button> ${isBatch?'':`<button data-remove="${i}">Delete</button>`}</td></tr>`).join('')}</tbody></table></div>`
  $(id).querySelectorAll('[data-open]').forEach(b=>b.onclick=()=>open(list[b.dataset.open]))
  $(id).querySelectorAll('[data-remove]').forEach(b=>b.onclick=async()=>{
    if(confirm('Delete this saved inspection from this browser?')){
      await transact(s=>s.delete(list[b.dataset.remove].id))
      await showHistory(open)
    }
  })
  if(isBatch){
    $('exportBatch').onclick=()=>exportRows(list)
    $('saveBatch').disabled=!data.length
    $('saveBatch').onclick=()=>save(data)
  }
}
export async function showHistory(open){
  history=(await transact(store=>store.getAll())).sort((a,b)=>b.saved.localeCompare(a.saved))
  $('filter').oninput=()=>{
    const filtered=history.filter(r=>(r.name+' '+top(r)).toLowerCase().includes($('filter').value.toLowerCase()))
    render('log',filtered,open)
    $('csv').disabled=!filtered.length
    $('csv').onclick=()=>exportRows(filtered)
  }
  $('filter').oninput()
}
export function setupBatch(open){
  function choose(input){
    if(running)return
    notice()
    files=Array.from(input)
    if(files.length>100){notice('Choose 100 files or fewer.');files=[]}
    $('progress').textContent=files.length+' selected'
    $('runBatch').disabled=!files.length
    $('batchResult').replaceChildren()
    batch=[]
  }
  $('many').onchange=e=>choose(e.target.files)
  $('drop').ondragover=e=>e.preventDefault()
  $('drop').ondrop=e=>{e.preventDefault();choose(e.dataTransfer.files)}
  $('runBatch').onclick=async()=>{
    if(running){cancel=true;return}
    batch=[]
    $('batchResult').replaceChildren()
    running=$('many').disabled=$('batchLimit').disabled=true
    cancel=false
    $('runBatch').textContent='Stop batch'
    for(const file of files){
      if(cancel)break
      $('progress').textContent=`Processing ${batch.length+1} of ${files.length} · ${file.name}`
      try{batch.push(await record(file,file.name,+$('batchLimit').value))}
      catch(error){batch.push({name:file.name,error:error.message})}
    }
    running=$('many').disabled=$('batchLimit').disabled=false
    $('runBatch').textContent='Run batch'
    $('progress').textContent=`${batch.length} of ${files.length} processed · ${batch.length-valid(batch).length} errors`
    render('batchResult',batch,open)
  }
}
