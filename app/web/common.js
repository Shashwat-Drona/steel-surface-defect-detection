export const $=id=>document.getElementById(id)
export const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
export const pct=n=>(100*n).toFixed(1)+'%'
export const label=s=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase())
export const top=r=>label(r.classes[r.scores.indexOf(Math.max(...r.scores))])
export const boxes=r=>r.boxes.filter(b=>b[4]>=r.limit)
export const key=i=>String(i+1).padStart(2,'0')
export const sample=name=>'/api/sample/'+encodeURIComponent(name)
export function notice(message=''){
  $('notice').hidden=!message
  $('notice').textContent=message
}
let timer
export function toast(message){
  clearTimeout(timer)
  $('toast').hidden=false
  $('toast').textContent=message
  timer=setTimeout(()=>$('toast').hidden=true,3000)
}
export async function analyze(file,frame=false){
  if(file.size>16*1024*1024)throw Error('Select a file smaller than 16 MB.')
  const response=await fetch('/api/inspect?frame='+frame,{method:'POST',body:file})
  if(!response.ok){
    const problem=await response.json().catch(()=>null)
    throw Error(problem?.detail||'Inspection failed. Check the local server.')
  }
  return response.json()
}
export function download(blob,name){
  const a=document.createElement('a')
  a.href=URL.createObjectURL(blob)
  a.download=name
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
export function csv(rows,name){
  function quote(value){
    let text=String(value??'')
    if(/^[\s]*[=+@-]/.test(text))text="'"+text
    return '"'+text.replaceAll('"','""')+'"'
  }
  download(new Blob(['\ufeff'+rows.map(r=>r.map(quote).join(',')).join('\r\n')],{type:'text/csv'}),name+'.csv')
}
export function draw(canvas,image,r,selected=-1,moving=false){
  const ctx=canvas.getContext('2d')
  const scale=canvas.width/r.width
  ctx.drawImage(image,0,0,canvas.width,canvas.height)
  const size=Math.max(12,Math.round(Math.min(canvas.width,canvas.height)*.032))
  ctx.font='bold '+size+'px Arial'
  ctx.textBaseline='top'
  ctx.lineWidth=Math.max(2,size/7)
  boxes(r).forEach(([x,y,right,bottom,p,c],i)=>{
    ctx.globalAlpha=selected<0||selected===i?1:.3
    const w=(right-x)*scale,h=(bottom-y)*scale
    x*=scale
    y*=scale
    ctx.strokeStyle=ctx.fillStyle='#ffb54d'
    ctx.strokeRect(x+1,y+1,w-2,h-2)
    const text=moving?label(r.classes[c])+' '+Math.round(p*100)+'%':key(i)
    const width=ctx.measureText(text).width+size*.7
    const left=Math.min(x,canvas.width-width)
    const up=y>size*1.55?y-size*1.5:Math.min(y,canvas.height-size*1.5)
    ctx.fillRect(left,up,width,size*1.5)
    ctx.fillStyle='#271b0d'
    ctx.fillText(text,left+size*.35,up+size*.25)
  })
  ctx.globalAlpha=1
}
export function imageFrom(url){
  const img=new Image()
  img.src=url
  return img.decode().then(()=>img)
}
export async function preview(file){
  const url=URL.createObjectURL(file)
  try{return await imageFrom(url)}finally{URL.revokeObjectURL(url)}
}
export const jpeg=canvas=>new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.94))
export function fit(canvas,r,edge){
  const scale=edge/Math.max(r.width,r.height)
  canvas.width=Math.max(1,Math.round(r.width*scale))
  canvas.height=Math.max(1,Math.round(r.height*scale))
}
