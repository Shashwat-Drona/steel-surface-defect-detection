import {$,analyze,jpeg,draw,fit,download,notice,csv,esc,label} from './common.js'

const source=$('source'), screen=$('screen')
let running=false,stop=false,output=null,rows=[]
export function stopFeed(){
  stop=true
  source.srcObject?.getTracks().forEach(track=>track.stop())
}
window.addEventListener('pagehide',stopFeed)
const sleep=ms=>new Promise(done=>setTimeout(done,ms))
function event(name,action){
  return new Promise((resolve,reject)=>{
    function finish(error){
      clearTimeout(timer)
      source.removeEventListener(name,ok)
      source.removeEventListener('error',fail)
      if(error)reject(error)
      else resolve()
    }
    const ok=()=>finish(),fail=()=>finish(Error('Cannot read this video. Try a browser-compatible MP4 or WebM.'))
    const timer=setTimeout(fail,15000)
    source.addEventListener(name,ok,{once:true})
    source.addEventListener('error',fail,{once:true})
    action()
  })
}
async function process(file){
  if(running)return
  running=true
  stop=false
  notice()
  output=null
  rows=[['Source time (s)','Frame','Detection count','Threshold','Regions (x1,y1,x2,y2,score,class)']]
  $('videoBtn').disabled=$('camera').disabled=$('videoLimit').disabled=true
  $('stop').disabled=false
  $('videoDownload').hidden=$('videoCSV').hidden=true
  $('feedName').textContent=file?.name||'Local camera'
  $('duration').textContent='Opening source…'
  $('counts').textContent='Waiting for frames'
  $('fps').textContent='Starting'
  const raw=document.createElement('canvas'),chunks=[]
  const limit=+$('videoLimit').value
  let recorder,stream,url,finished,total=0,n=0
  try{
    if(file){
      url=URL.createObjectURL(file)
      await event('loadeddata',()=>{source.src=url})
      if(!Number.isFinite(source.duration)){
        await event('seeked',()=>{source.currentTime=1e8})
        await event('seeked',()=>{source.currentTime=0})
      }
      if(!Number.isFinite(source.duration))throw Error('Video duration is unavailable.')
    }else{
      if(!navigator.mediaDevices)throw Error('Camera access requires localhost and browser permission.')
      stream=await navigator.mediaDevices.getUserMedia({video:true,audio:false})
      if(stop)return
      source.srcObject=stream
      await source.play()
    }
    if(stop)return
    const dims={width:source.videoWidth,height:source.videoHeight}
    const edge=Math.min(1280,Math.max(dims.width,dims.height))
    fit(raw,dims,edge)
    fit(screen,dims,edge)
    screen.hidden=false
    $('emptyFeed').hidden=true
    if(window.MediaRecorder&&MediaRecorder.isTypeSupported('video/webm')&&screen.captureStream){
      recorder=new MediaRecorder(screen.captureStream(25),{mimeType:'video/webm',videoBitsPerSecond:3000000})
      recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
      finished=new Promise(done=>recorder.onstop=done)
    }else notice('WebM recording unavailable in this browser. Use Chrome or Edge for video export.')
    const counts={}
    const start=performance.now()
    while(!stop&&(!file||n/5<source.duration)){
      const tick=performance.now()
      const t=file?n/5:(tick-start)/1000
      if(file&&n)await event('seeked',()=>{source.currentTime=t})
      if(stream&&!stream.active)break
      raw.getContext('2d').drawImage(source,0,0,raw.width,raw.height)
      const r=await analyze(await jpeg(raw),true)
      if(stop)break
      r.limit=limit
      const boxes=r.boxes.filter(b=>b[4]>=limit)
      if(!n&&recorder)recorder.start(1000)
      draw(screen,raw,r,-1,true)
      ++n
      total+=boxes.length
      for(const b of boxes){
        const name=label(r.classes[b[5]])
        counts[name]=(counts[name]||0)+1
      }
      rows.push([t.toFixed(2),n,boxes.length,limit,JSON.stringify(boxes.map(b=>[...b.slice(0,5),r.classes[b[5]]]))])
      $('counts').innerHTML=`<h3>${total} region observations</h3>`+Object.entries(counts).map(([name,count])=>`<div class="row"><span>${esc(name)}</span><b>${count}</b></div>`).join('')
      $('duration').textContent=`${t.toFixed(1)} s ${file?'/ '+source.duration.toFixed(1)+' s':''} · ${n} frames · ${boxes.length} regions now`
      if(file)await sleep(Math.max(0,200-(performance.now()-tick)))
      $('fps').textContent=(n*1000/(performance.now()-start)).toFixed(1)+' FPS'
    }
  }catch(e){notice(e.message)}
  finally{
    stream?.getTracks().forEach(t=>t.stop())
    source.pause()
    source.srcObject=null
    source.removeAttribute('src')
    source.load()
    if(url)URL.revokeObjectURL(url)
    if(recorder?.state==='recording'){
      recorder.stop()
      await finished
    }
    recorder?.stream.getTracks().forEach(t=>t.stop())
    if(chunks.length){
      output=new Blob(chunks,{type:'video/webm'})
      $('videoDownload').hidden=false
    }
    $('videoCSV').hidden=n===0
    $('fps').textContent=n?stop?'Stopped':'Complete':'Idle'
    if(!n)$('duration').textContent='No frames processed'
    running=$('videoBtn').disabled=$('camera').disabled=$('videoLimit').disabled=false
    $('stop').disabled=true
  }
}
$('camera').onclick=()=>process(null)
$('videoBtn').onclick=()=>$('movie').click()
$('movie').onchange=e=>{
  const f=e.target.files[0]
  e.target.value=''
  if(f)process(f)
}
$('stop').onclick=stopFeed
$('videoDownload').onclick=()=>download(output,'inspection.webm')
$('videoCSV').onclick=()=>csv(rows,'frames')
