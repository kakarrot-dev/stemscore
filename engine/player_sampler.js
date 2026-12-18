// 每首歌只嵌入相应键区，多个乐器和力度层可以共用同一份 FLAC。
const sampleBuffers=new Map();
async function loadSamples(t){
  if(!t.zones?.length)return;
  async function decodeZone(zone){
    const key=zone.sample;
    if(!sampleBuffers.has(key)){
      const task=ctx.decodeAudioData(bytes(sampler.audio[key]).buffer)
        .catch(error=>{sampleBuffers.delete(key);throw error});
      sampleBuffers.set(key,task)
    }
    zone.buffer=await sampleBuffers.get(key)
  }
  for(let i=0;i<t.zones.length;i+=4)await Promise.all(t.zones.slice(i,i+4).map(decodeZone))
}
function pedalIntervals(controls){
  const pedals=[];
  let start=null;
  for(const [at,cc,value] of controls||[]){
    if(cc!==64)continue;
    if(value>=64)start??=at;
    else if(start!=null){
      if(at>start)pedals.push([start,at]);
      start=null
    }
  }
  if(start!=null&&start<D)pedals.push([start,D]);
  return pedals
}
function sampleLayers(t,p,v){
  // 改谱可能超出原曲的键区。旋律可就近移调，鼓的键号则代表不同乐器。
  let distance=Infinity,nearest=null,layers=[];
  for(const z of t.zones){
    if(v<z.vlo||v>z.vhi)continue;
    const gap=Math.max(0,z.lo-p,p-z.hi);
    if(gap>distance||gap&&isDrum(t))continue;
    const key=clamp(p,z.lo,z.hi);
    if(gap<distance){distance=gap;nearest=key;layers=[]}
    if(key!==nearest)continue;
    layers.push(z)
  }
  return layers
}
function preparePerformance(t){
  const drum=isDrum(t),family=Math.floor((t.program??0)/8);
  const bass=family===4||t.id==='double-bass',piano=family===0,guitar=family===3;
  const last=new Map(),timing=new Map();
  let closed=Infinity;
  // 尾音独立于 MIDI 按键时值。踩镲会截断开镲，同弦复击会止住上一音。
  for(let i=t.notes.length-1;i>=0;i--){
    const note=t.notes[i],[on,,p]=note,layers=sampleLayers(t,p,note[3]);
    const release=bass ? .095 : guitar ? .36 : piano ? clamp(.59-(p-48)*.006,.25,.68) : .16;
    let off=endOfNote(t,note);
    let end=off+release*speed;
    if(drum&&layers.length){
      const natural=Math.max(...layers.map(z=>z.buffer.duration/2**((p-z.root)/12)));
      end=on+Math.min(natural,p===42 ? .18 : p===46 ? 1.4 : 3.5)*speed;
      if(p===46)end=Math.min(end,closed+.012*speed);
      if(p===42||p===44)closed=on;
      off=Math.max(on,end-.014*speed)
    }else if(!drum){
      const next=last.get(p)??Infinity;
      end=Math.min(end,next+(piano ? .065 : .016)*speed);
      off=Math.min(off,next)
    }
    timing.set(note,{on,off,end,layers,bass,piano,guitar});
    last.set(p,on)
  }
  // 仅将完全同刻的木吉他和弦错开数毫秒，已识别的分解和弦保留原时序。
  if(guitar&&[24,25].includes(t.program)){
    for(let i=0,j;i<t.notes.length;i=j){
      j=i+1;
      while(j<t.notes.length&&t.notes[j][0]===t.notes[i][0])j++;
      if(j-i<3||j-i>6)continue;
      const chord=t.notes.slice(i,j).sort((a,b)=>a[2]-b[2]);
      const spacing=Math.min(.007,...chord.map(n=>n[1]/(2*chord.length)));
      chord.forEach((n,k)=>{timing.get(n).on+=spacing*k})
    }
  }
  t.timing=timing
}
function sampleOutput(item,amount){
  if(item.input)return item.input;
  const input=item.input=ctx.createGain();
  input.connect(item.g);
  // 两侧早期反射很轻，湿声也经过本轨音量，独听与停播时一起退出。
  if(ctx.createStereoPanner&&amount){
    for(const [delay,side] of [[.017,-.65],[.029,.65]]){
      const tap=ctx.createDelay(.04),pan=ctx.createStereoPanner(),wet=ctx.createGain();
      tap.delayTime.value=delay;pan.pan.value=side;wet.gain.value=amount;
      input.connect(tap).connect(pan).connect(wet).connect(item.g)
    }
  }
  return input
}
function playSample(item,t,note,from,to,base){
  const [start,,p,v]=note,{on,off,end,layers,bass,piano,guitar}=t.timing.get(note);
  from=Math.max(from,on);
  if(from>=to)return;
  const drum=isDrum(t),hat=drum&&[42,44,46].includes(p);
  const when=base+from/speed,stop=base+to/speed,elapsed=(from-on)/speed;
  const touch=v/127,trim=hat ? .40 : drum ? (p===36 ? .94 : .80) : bass ? .84 : 1;
  const output=sampleOutput(item,bass ? 0 : drum ? .05 : .085);
  for(const z of layers){
    const rate=2**((p-z.root)/12),duration=z.buffer.duration;
    const looped=!drum&&z.loopEnd>z.loopStart&&z.loopEnd<=duration+.0001;
    let offset=elapsed*rate;
    if(looped&&offset>=z.loopEnd)offset=z.loopStart+(offset-z.loopStart)%(z.loopEnd-z.loopStart);
    if(offset>=duration)continue;
    const src=ctx.createBufferSource(),env=ctx.createGain();
    src.buffer=z.buffer;src.playbackRate.value=rate;
    if(looped){src.loop=true;src.loopStart=z.loopStart;src.loopEnd=z.loopEnd}
    bendPitch(src.detune,t.curves?.get(start+':'+p),from,to,base);
    // 弱奏收暗高频，同时保留击弦和拨弦起音。循环采样的后段继续衰减。
    const tone=ctx.createBiquadFilter();
    const hz=440*2**((p-69)/12);
    const cutoff=drum?6400+12900*touch:bass?700+6100*touch**1.6:
      guitar||piano?Math.max(5*hz,1800+14300*touch**1.45):5200+13700*touch;
    tone.type='lowpass';tone.frequency.value=Math.min(ctx.sampleRate*.48,cutoff);tone.Q.value=-3;
    const amp=z.gain*trim*touch**1.1;
    const decay=looped ? (guitar ? 1.45 : piano ? .84 : bass ? .58 : 0) : 0;
    const levelAt=x=>amp*Math.exp(-decay*Math.max(0,(x-on)/speed-z.loopStart/rate))*
      (x<=off?1:Math.exp(-5*(x-off)/(end-off)));
    const fade=Math.min((stop-when)/4,elapsed>.002 ? .003 : .0006);
    const hold=clamp(base+off/speed,when+fade,stop-fade);
    env.gain.setValueAtTime(0,when);
    env.gain.linearRampToValueAtTime(levelAt(from),when+fade);
    env.gain.exponentialRampToValueAtTime(Math.max(.000001,levelAt((hold-base)*speed)),hold);
    env.gain.exponentialRampToValueAtTime(Math.max(.000001,levelAt(to)),stop-fade);
    env.gain.linearRampToValueAtTime(0,stop);
    src.connect(tone).connect(env);
    let last=env;
    if(t.expression?.length){
      last=ctx.createGain();expression(t,last,from,to,base);env.connect(last)
    }
    if(z.pan){
      const pan=ctx.createStereoPanner();pan.pan.value=z.pan;last.connect(pan);last=pan
    }
    last.connect(output);item.sources.add(src);
    src.onended=()=>{item.sources.delete(src);src.disconnect();last.disconnect()};
    src.start(when,offset);src.stop(stop)
  }
}
