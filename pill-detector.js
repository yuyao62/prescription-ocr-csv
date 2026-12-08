/* Whole-object detection; inference and photos stay in the browser.
 * Model source and licensing: see PILL_MODEL.md. */
(() => {
  'use strict';
  const MODEL_ROOT = 'https://huggingface.co/piky/yolo11/resolve/9ec04d28c48d342906ccaee863a08a6a6394dbc1/';
  const RUNTIME = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
  let sessionPromise,sessionKey;
  async function modelBytes(fast){
    const url=MODEL_ROOT+(fast?'yolo11n.onnx':'yolo11m.onnx'),expected=fast?5356820:40287669;
    let cache;
    try{cache=await caches.open('wy-pill-models-v1');const hit=await cache.match(url);if(hit){const bytes=await hit.arrayBuffer();if(bytes.byteLength===expected)return new Uint8Array(bytes);await cache.delete(url);}}catch{/* Private browsing or quota restrictions must not block inference. */}
    const response=await fetch(url);if(!response.ok)throw Error('模型下載失敗，請檢查網路後重試。');
    const bytes=await response.arrayBuffer();if(bytes.byteLength!==expected)throw Error('模型下載不完整，請重試。');
    if(cache)cache.put(url,new Response(bytes,{headers:{'Content-Type':'application/octet-stream'}})).catch(()=>{});
    return new Uint8Array(bytes);
  }
  async function session(fast=false) {
    const key=fast?'fast':'accurate';
    // All calls are serialized. Release the other model before switching to
    // avoid holding both models' WASM allocations on a phone.
    if(sessionPromise&&sessionKey!==key){const old=await sessionPromise;sessionPromise=null;await old.release();}
    sessionKey=key;
    if (!sessionPromise) sessionPromise = (async () => {
      if (!window.ort) await new Promise((resolve,reject) => {
        const script=document.createElement('script');script.src=RUNTIME+'ort.wasm.min.js';
        script.onload=resolve;script.onerror=()=>{script.remove();reject(Error('辨識程式下載失敗，請檢查網路後重試。'));};
        document.head.append(script);
      });
      ort.env.wasm.wasmPaths=RUNTIME;
      ort.env.wasm.numThreads=1;
      const bytes=await modelBytes(fast);
      return ort.InferenceSession.create(bytes,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
    })().catch(error=>{sessionPromise=null;throw error;});
    return sessionPromise;
  }
  function suppress(boxes) {
    const selected=[];
    for(const b of boxes.sort((a,b)=>b.score-a.score)) {
      const duplicate=selected.some(q=>{
        const intersection=Math.max(0,Math.min(b.x1,q.x1)-Math.max(b.x0,q.x0))*Math.max(0,Math.min(b.y1,q.y1)-Math.max(b.y0,q.y0));
        const ab=(b.x1-b.x0)*(b.y1-b.y0),aq=(q.x1-q.x0)*(q.y1-q.y0);
        // Remove duplicate classes and a partial box inside the same full object.
        return intersection/Math.max(1e-6,ab+aq-intersection)>.45 || intersection/Math.max(1e-6,Math.min(ab,aq))>.8;
      });
      if(!duplicate)selected.push(b);
    }
    return selected;
  }
  async function detect(source,fast=false) {
    const net=await session(fast),side=640,scale=Math.min(side/source.width,side/source.height);
    const w=Math.round(source.width*scale),h=Math.round(source.height*scale);
    const left=Math.floor((side-w)/2),top=Math.floor((side-h)/2);
    const canvas=document.createElement('canvas');canvas.width=canvas.height=side;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.fillStyle='rgb(114,114,114)';ctx.fillRect(0,0,side,side);
    ctx.drawImage(source,left,top,w,h);
    const pixels=ctx.getImageData(0,0,side,side).data,plane=side*side,input=new Float32Array(3*plane);
    for(let p=0;p<plane;p++){input[p]=pixels[p*4]/255;input[plane+p]=pixels[p*4+1]/255;input[2*plane+p]=pixels[p*4+2]/255;}
    const tensor=new ort.Tensor('float32',input,[1,3,side,side]);let output;
    try {
      output=await net.run({[net.inputNames[0]]:tensor});
      const result=output[net.outputNames[0]],data=result.data,n=result.dims[2],channels=result.dims[1];
      if(channels!==8)throw Error('模型輸出格式不符，請重新整理網頁。');
      const boxes=[];
      for(let i=0;i<n;i++) {
        let cls=0,score=data[4*n+i];
        for(let c=1;c<4;c++)if(data[(4+c)*n+i]>score){score=data[(4+c)*n+i];cls=c;}
        // Model labels: capsule, damaged-pill, foreign-matter, tablet.
        if((cls!==0 && cls!==3)||score<.12)continue;
        const x=data[i],y=data[n+i],bw=data[2*n+i],bh=data[3*n+i];
        const x0=Math.max(0,(x-bw/2-left)/scale),y0=Math.max(0,(y-bh/2-top)/scale);
        const x1=Math.min(source.width,(x+bw/2-left)/scale),y1=Math.min(source.height,(y+bh/2-top)/scale);
        if(![x0,y0,x1,y1,score].every(Number.isFinite)||x1<=x0||y1<=y0)continue;
        boxes.push({x0,y0,x1,y1,score,kind:cls===0?'capsule':'tablet'});
      }
      return suppress(boxes).map(b=>({...b,x:(b.x0+b.x1)/2,y:(b.y0+b.y1)/2,uncertain:b.score<.5,area:(b.x1-b.x0)*(b.y1-b.y0)}));
    } finally {
      tensor.dispose();if(output)for(const value of Object.values(output))value.dispose();
    }
  }
  async function detectDetailed(source,fast,detailed){
    const points=await detect(source,fast);
    if(!detailed)return points;
    // Overlapping crops enlarge small pills without loading another model.
    // Reject crop-edge boxes: the complete object is retained in another crop
    // or the whole-image pass. All inference stays serialized on one session.
    const width=Math.round(source.width*.6),height=Math.round(source.height*.6);
    const crop=document.createElement('canvas');crop.width=width;crop.height=height;
    const ctx=crop.getContext('2d');
    for(const top of [0,source.height-height])for(const left of [0,source.width-width]){
      ctx.clearRect(0,0,width,height);ctx.drawImage(source,left,top,width,height,0,0,width,height);
      const local=await detect(crop,fast);
      for(const p of local){
        if(p.x0<3 || p.y0<3 || p.x1>width-3 || p.y1>height-3)continue;
        points.push({...p,x0:p.x0+left,x1:p.x1+left,y0:p.y0+top,y1:p.y1+top,x:p.x+left,y:p.y+top});
      }
    }
    return suppress(points);
  }
  // Verify small white-tablet candidates against the solid interiors of
  // ordinary tablets in this image. Do not apply this rule to colored mixtures.
  function verifyWhiteInteriors(source,points){
    const tablets=points.filter(p=>p.kind==='tablet' && p.score>=.5);
    if(tablets.length<5)return points;
    const median=values=>values.sort((a,b)=>a-b)[Math.floor(values.length/2)];
    const area=median(tablets.map(p=>p.area));
    const anchors=tablets.filter(p=>p.area>=area*.65 && p.area<=area*1.6);
    if(anchors.length<5)return points;
    const ctx=source.getContext('2d',{willReadFrequently:true});
    const {data}=ctx.getImageData(0,0,source.width,source.height);
    const sample=p=>{
      const values=[],colors=[];
      for(let iy=-3;iy<=3;iy++)for(let ix=-3;ix<=3;ix++){
        if(ix*ix+iy*iy>9)continue;
        const x=Math.max(0,Math.min(source.width-1,Math.round(p.x+ix*(p.x1-p.x0)*.1)));
        const y=Math.max(0,Math.min(source.height-1,Math.round(p.y+iy*(p.y1-p.y0)*.1)));
        const i=(y*source.width+x)*4,r=data[i],g=data[i+1],b=data[i+2];
        values.push((r+g+b)/3);colors.push(Math.max(r,g,b)-Math.min(r,g,b));
      }
      return {values,light:median(values.slice()),chroma:median(colors)};
    };
    const refs=anchors.map(sample),light=median(refs.map(p=>p.light));
    if(light<145 || refs.some(p=>p.chroma>35) ||
      refs.filter(p=>Math.abs(p.light-light)>35).length>refs.length*.2)return points;
    return points.filter(p=>{
      if(p.kind!=='tablet' || p.area>=area*.65)return true;
      const patch=sample(p),solid=patch.values.filter(v=>v>=light-40).length/patch.values.length;
      // Narrow silver highlights have a bright line but no solid tablet face.
      return solid>=.65;
    });
  }
  // Reject a compressed, dark mirror image immediately beside a bright two-tone
  // capsule. Require a matching color and a nearby full-size real object;
  // never reject objects based solely on darkness or proximity to the tray rim.
  function rejectCapsuleReflections(source,points){
    const capsules=points.filter(p=>p.kind==='capsule' && p.score>=.5);
    if(capsules.length<5)return points;
    const areas=capsules.map(p=>p.area).sort((a,b)=>a-b),typical=areas[Math.floor(areas.length/2)];
    const {data}=source.getContext('2d',{willReadFrequently:true}).getImageData(0,0,source.width,source.height);
    const stats=p=>{
      let bright=0,dark=0,n=0,colored=0,channels=[0,0,0];
      for(let j=1;j<=9;j++)for(let i=1;i<=9;i++){
        const x=Math.min(source.width-1,Math.max(0,Math.round(p.x0+(p.x1-p.x0)*i/10)));
        const y=Math.min(source.height-1,Math.max(0,Math.round(p.y0+(p.y1-p.y0)*j/10)));
        const k=(y*source.width+x)*4,r=data[k],g=data[k+1],b=data[k+2],hi=Math.max(r,g,b),lo=Math.min(r,g,b);
        n++;if(lo>135 && hi-lo<55)bright++;if(hi<105)dark++;
        if(hi-lo>20 && (hi-lo)/Math.max(1,hi)>.32){colored++;channels[0]+=r/hi;channels[1]+=g/hi;channels[2]+=b/hi;}
      }
      return {bright:bright/n,dark:dark/n,colored:colored/n,hue:channels.map(v=>v/Math.max(1,colored))};
    };
    const info=new Map(points.map(p=>[p,stats(p)]));
    return points.filter(p=>{
      const a=info.get(p),w=p.x1-p.x0,h=p.y1-p.y0;
      if(p.area>typical*.8 || a.bright>.10 || a.dark<.30 || a.colored<.08)return true;
      return !capsules.some(q=>{
        if(q===p || q.area<typical*.7 || q.area<p.area*1.45)return false;
        const b=info.get(q),qw=q.x1-q.x0,qh=q.y1-q.y0;
        if(b.bright<.20 || b.colored<.15 || a.dark<b.dark+.15)return false;
        if(Math.hypot(...a.hue.map((v,i)=>v-b.hue[i]))>.36)return false;
        const nearHorizontal=qw>qh*1.35 && h<qh*.85 && Math.abs(p.x-q.x)<qw*.25 && Math.abs(p.y-q.y)<qh*1.15;
        const nearVertical=qh>qw*1.35 && w<qw*.85 && Math.abs(p.y-q.y)<qh*.25 && Math.abs(p.x-q.x)<qw*1.15;
        return nearHorizontal || nearVertical;
      });
    });
  }
  // A stale photo's result is discarded by the UI; serialize inference so
  // repeated photo/mode changes never run the same WASM session concurrently.
  let pending=Promise.resolve(),latest=0,lastSource,lastFast,lastDetailed,lastPoints;
  window.PillObjectDetector={detect(source,{fast=false,detailed=false,confidence=.5}={}){
    const threshold=Number.isFinite(confidence)?Math.max(.12,Math.min(.8,confidence)):.5;
    const select=points=>{
      const accepted=points.filter(p=>p.score>=threshold).map(p=>({...p}));
      // Estimate size from solid detections before applying the user's slider.
      // Otherwise lowering confidence can let many tiny rim fragments redefine
      // the reference size. Compare like classes so capsules retain their shape.
      const reference=kind=>{
        const same=points.filter(p=>p.kind===kind && p.score>=.5 &&
          Math.max((p.x1-p.x0)/(p.y1-p.y0),(p.y1-p.y0)/(p.x1-p.x0))<=3.5);
        const areas=same.map(p=>p.area).sort((a,b)=>a-b);
        return areas.length>=5 ? areas[Math.floor(areas.length/2)] : 0;
      };
      const typical={tablet:reference('tablet'),capsule:reference('capsule')};
      return accepted.filter(p=>{
        const area=typical[p.kind];
        if(!area)return true;
        const aspect=Math.max((p.x1-p.x0)/(p.y1-p.y0),(p.y1-p.y0)/(p.x1-p.x0));
        // A small highlight is not a whole object, even at high model confidence.
        if(p.area<area*.22)return false;
        if(p.area<area*.55 && aspect>(p.kind==='tablet'?2.2:4))return false;
        return !(p.score<.5 && p.area<area*.35);
      }).map(p=>({...p,uncertain:p.uncertain ||
        Boolean(typical[p.kind] && p.area<typical[p.kind]*.55)}));
    };
    const request=++latest;
    const run=pending.then(async()=>{
      if(request!==latest)return [];
      // The input canvas is immutable; return copies so manual edits cannot
      // alter the cached automatic results used by the reset button.
      if(source===lastSource&&fast===lastFast&&detailed===lastDetailed&&lastPoints)return select(lastPoints);
      const points=rejectCapsuleReflections(source,verifyWhiteInteriors(source,await detectDetailed(source,fast,detailed)));
      lastSource=source;lastFast=fast;lastDetailed=detailed;lastPoints=points;
      return select(points);
    });
    pending=run.catch(()=>{});return run;
  }};
})();
