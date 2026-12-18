// 慢放采用波形相似重叠相加。每一粒仍按原采样率播放，左右声道共享同一个对齐位置。
// 按需排程一小段，不为整首歌另建变速副本。
function slowRecording(item,audio,when,point,delay){
  const sr=audio.sampleRate,hop=Math.round(.036*sr),radius=Math.round(.012*sr);
  const begin=loop?.[0]??0,stop=loop?.[1]??D,rate=speed;
  const channels=Array.from({length:audio.numberOfChannels},(_,c)=>audio.getChannelData(c));
  const lower=Math.max(0,Math.round((begin-delay)*sr));
  const upper=Math.min(audio.length,Math.round((stop-delay)*sr));
  const tail=channels.map(()=>new Float32Array(hop));
  let first=true,cursor=point,next=when;
  // 对突发起音单独对齐。仅靠相关性匹配时，前面若是静音，重叠区会重复同一次敲击。
  function attacks(from,to){
    const step=Math.round(.002*sr),peaks=[];
    let recent=0,last=-Infinity;
    const start=Math.max(lower,Math.floor((from-3*hop)/step)*step);
    for(let i=start;i<Math.min(to+2*hop,upper);i+=step){
      let peak=0,index=i;
      for(const samples of channels){
        for(let j=i;j<Math.min(i+step,upper);j++){
          const value=Math.abs(samples[j]);
          if(value>peak){peak=value;index=j}
        }
      }
      if(peak>Math.max(.00015,recent*3.5)&&index-last>2*hop){peaks.push(index);last=index}
      recent=Math.max(peak,recent*.86)
    }
    return peaks
  }
  // 在计划位置附近寻找与上一粒尾部最相似的接缝。粗搜后逐采样细调。
  function align(target){
    if(first||target<lower||target>=upper-hop)return target;
    const lo=Math.max(lower,target-radius),hi=Math.min(upper-hop,target+radius);
    let best=target,score=-Infinity;
    function compare(start){
      let ab=0,aa=0,bb=0;
      for(let c=0;c<channels.length;c++){
        const a=tail[c],b=channels[c];
        for(let j=0;j<hop;j+=12){
          const u=a[j],v=b[start+j];
          ab+=u*v;aa+=u*u;bb+=v*v;
        }
      }
      const fit=2*ab/(aa+bb+1e-9)-.04*Math.abs(target-start)/radius;
      if(fit>score){score=fit;best=start}
    }
    for(let i=lo;i<=hi;i+=8)compare(i);
    const coarse=best;
    for(let i=Math.max(lo,coarse-7);i<=Math.min(hi,coarse+7);i++)compare(i);
    return best
  }
  function pump(){
    while(next<ctx.currentTime+.8){
      const frames=Math.min(hop*9,Math.round((stop-cursor)*sr/rate));
      if(frames<=0){
        if(!loop)return;
        cursor=begin;first=true;continue
      }
      const block=ctx.createBuffer(channels.length,frames,sr),origin=(cursor-delay)*sr;
      const hits=attacks(origin,origin+frames*rate);
      for(let n=0;n<frames;n+=hop){
        const center=origin+(n+hop)*rate;
        const hit=hits.find(k=>Math.abs(k-center)<hop+radius);
        const start=hit===undefined?align(Math.round(center-hop)):
          Math.round(hit-hop-(hit-center)/rate);
        for(let c=0;c<channels.length;c++){
          const src=channels[c],dest=block.getChannelData(c),prev=tail[c];
          for(let j=0;j<hop;j++){
            const k=start+j,mix=first?1:j/hop;
            const value=k>=lower&&k<upper?src[k]:0;
            if(n+j<frames)dest[n+j]=prev[j]*(1-mix)+value*mix;
            prev[j]=k+hop>=lower&&k+hop<upper?src[k+hop]:0;
          }
        }
        first=false;
      }
      const source=ctx.createBufferSource();
      source.buffer=block;source.connect(item.g);item.sources.add(source);
      source.onended=()=>{item.sources.delete(source);source.disconnect()};
      if(next+frames/sr>ctx.currentTime)source.start(Math.max(next,ctx.currentTime),Math.max(0,ctx.currentTime-next));
      else{item.sources.delete(source);source.disconnect()}
      next+=frames/sr;cursor+=frames*rate/sr;
    }
    item.timer=setTimeout(pump,160)
  }
  pump()
}

const drumNames={36:'底鼓',38:'军鼓',41:'低通鼓',42:'闭镲',45:'中通鼓',46:'开镲',48:'高通鼓',54:'铃鼓',63:'高康加',64:'低康加'};
function noteName(t,p){return isDrum(t)?drumNames[p]||'打击乐 '+p:pitch(p)}
function drumSound(p){
  if(drumSounds.has(p))return drumSounds.get(p);
  const sound=ctx.createBuffer(1,Math.ceil((p===46?.75:.4)*ctx.sampleRate),ctx.sampleRate);
  const samples=sound.getChannelData(0),hz=({41:95,45:128,48:169,63:330,64:250})[p];
  let previous=0;
  for(let i=0;i<samples.length;i++){
    const t=i/ctx.sampleRate,noise=Math.random()*2-1;
    if(p<=36)samples[i]=Math.sin(2*Math.PI*(52*t+1.6*(1-Math.exp(-45*t))))*Math.exp(-17*t);
    else if(p===38)samples[i]=(.34*Math.sin(2*Math.PI*185*t)+.66*noise)*Math.exp(-24*t);
    else if(hz)samples[i]=(.76*Math.sin(2*Math.PI*(hz*t+.5*(1-Math.exp(-65*t))))+.2*noise)*Math.exp(-16*t);
    else samples[i]=.5*(noise-previous)*Math.exp(-(p===46?8:p===54?19:45)*t);
    previous=noise;
  }
  drumSounds.set(p,sound);return sound
}
function endOfNote(t,note){
  const off=note[0]+note[1];
  const pedal=t.pedals?.find(([on,end])=>on<=off&&off<end);
  return pedal?pedal[1]:off
}
function expression(t,env,from,to,base){
  if(!t.expression?.length)return;
  let value=127;
  for(const [sec,,v] of t.expression){
    if(sec<=from)value=v;
    else if(sec<to)env.gain.setTargetAtTime(v/127,base+sec/speed,.015);
    else break;
  }
  env.gain.setValueAtTime(value/127,base+from/speed)
}

function highlight(a=0,b=0){
  $('lanes').style.setProperty('--a',100*a/D+'%');
  $('lanes').style.setProperty('--span',100*(b-a)/D+'%')
}
function updateLoop(){
  $('repeat').hidden=!loop;
  if(!loop){highlight();return}
  highlight(...loop);
  for(const [id,value] of [['from',loop[0]],['to',loop[1]]]){
    $(id).max=D;
    if(document.activeElement!==$(id))$(id).value=Number(value.toFixed(3))
  }
}
function setLoop(a,b,custom=false){
  if(!Number.isFinite(a+b)||a<0||b>D+.0005||b-a<.08){
    $('hint').textContent='请在曲内选择至少 0.08 秒的片段。';
    if(loop){$('from').value=loop[0].toFixed(3);$('to').value=loop[1].toFixed(3)}
    return
  }
  $('hint').textContent='';
  if(custom)$('loopSize').value='free';
  loop=[a,Math.min(D,b)];seek(a)
}
function bindWave(wave,i){
  wave.title='点按定位，拖选循环片段';
  const point=e=>{
    const r=wave.getBoundingClientRect();
    return clamp((e.clientX-r.left)/r.width,0,1)*D
  };
  let origin=null;
  wave.onpointerdown=e=>{
    if(e.button!==0)return;
    origin=e.clientX;wave.setPointerCapture(e.pointerId)
  };
  wave.onpointermove=e=>{
    if(origin===null||Math.abs(e.clientX-origin)<4)return;
    const a=point({clientX:origin}),b=point(e);
    highlight(Math.min(a,b),Math.max(a,b))
  };
  wave.onpointercancel=()=>{origin=null;updateLoop()};
  wave.onpointerup=e=>{
    if(origin===null)return;
    const a=point({clientX:origin}),b=point(e),drag=Math.abs(e.clientX-origin)>=4;
    origin=null;focus=i;
    if(drag&&Math.abs(a-b)>=.08)setLoop(Math.min(a,b),Math.max(a,b),true);
    else seek(Math.min(b,D-.001))
  }
}
function initTransport(){
  $('speed').onchange=()=>{
    const x=at();speed=Number($('speed').value);seek(x)
  };
  if(!info.meter){
    $('loopSize').options[1].textContent='4 拍';
    $('loopSize').options[2].textContent='8 拍'
  }
  if(!bpm&&!beats.length&&!tempoMap.length){
    for(const o of $('loopSize').options)o.hidden=o.value!=='16'&&o.value!=='free';
    $('loopSize').options[3].textContent='10 秒'
  }
  function repeat(a){
    const size=$('loopSize').value;
    if(size==='free')return;
    const count=size==='bar'?barBeats:size==='two'?barBeats*2:Number(size);
    setLoop(a,loopEnd(a,count))
  }
  $('loop').onclick=()=>{
    const x=at();
    if(loop){loop=null;seek(x);return}
    if($('loopSize').value==='free')$('loopSize').value='16';
    repeat(Math.min(x,Math.max(0,D-.5)))
  };
  $('loopSize').onchange=()=>repeat(loop[0]);
  $('from').onchange=$('to').onchange=()=>setLoop($('from').valueAsNumber,$('to').valueAsNumber,true)
}
