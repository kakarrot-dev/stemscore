// 校谱只修改内存里的演奏事件。FLAC、原始页面、未编辑轨及原始速度轨保持原样。
const edits=[],editable=[],review=demo?[]:info.review||[];
let currentPart=-1,chosen=null,reviewIndex=-1,view=null;
const part=()=>T[currentPart];
const noteId=n=>n[0]+':'+n[2];
const notice=(text,error=false)=>{
  $('editMsg').textContent=text;$('editMsg').classList.toggle('error',error)
};
function selectNote(note){
  chosen=note;
  const [on,d,p,v]=note||[Math.min(at(),Math.max(0,D-.1)),Math.min(.25,D),part().mid,85];
  $('keyNum').value=p;$('onset').value=on.toFixed(3);$('length').value=d.toFixed(3);$('velocity').value=v;
  $('noteLabel').textContent=noteName(part(),p);
  $('apply').disabled=$('removeNote').disabled=!note;
  view=null
}
function choosePart(i,jump=false){
  currentPart=i;focus=i;$('part').value=i;
  const t=part(),now=at();
  const note=t.notes.find(n=>n[0]+n[1]>now)??t.notes.at(-1);
  selectNote(note);
  $('pending').textContent='';
  if(jump&&note&&!loop&&!playing)seek(Math.max(0,note[0]-.12));
  else refresh()
}
function updateEditor(){
  const t=part();
  $('compareTrack').textContent=t.synth?'听录音':'听重建';
  $('compareTrack').disabled=!t.synth&&!t.notes.length;press($('compareTrack'),t.synth);
  $('pedal').hidden=!loop||!['piano','acoustic-piano','digital-piano'].includes(t.id);
  $('pedal').textContent=loop&&t.pedals.some(([a,b])=>a<loop[1]&&b>loop[0])?'循环内松踏板':'循环内加踏板';
  $('undo').disabled=!edits.length
}
function showEditor(show){
  $('editor').hidden=!show;press($('edit'),show);$('edit').setAttribute('aria-expanded',String(show));
  if(show){
    choosePart(editable.includes(focus)?focus:editable.find(i=>selected.has(i))??editable[0],true);
    notice('点音符修改，点空白定位。修改仅在本页有效，请及时保存 MIDI。')
  }
}
function nextReview(){
  reviewIndex=(reviewIndex+1)%review.length;
  const [sec,key,reason]=review[reviewIndex],i=T.findIndex(t=>t.id===key);
  if(!editable.includes(i))return;
  loop=null;T[i].synth=false;focus=i;
  const a=Math.max(0,sec-.35);
  choose([i]);setLoop(a,Math.min(D,sec+1.25),true);choosePart(i);
  const note=part().notes.find(n=>Math.abs(n[0]-sec)<.04);
  selectNote(note);
  if(!note)$('onset').value=sec.toFixed(3);
  $('pending').textContent=(reviewIndex+1)+' / '+review.length+' · '+reason;
  if(!playing&&!loading)start(a);
  frame(true)
}
function initEditor(){
  if(demo)return;
  $('full').hidden=!scoreIds().length;$('full').onclick=()=>fullScore();
  $('instrumental').hidden=!scoreIds(true).length||scoreIds().length===scoreIds(true).length;
  $('instrumental').onclick=()=>fullScore(true);
  for(const [i,t] of T.entries()){
    if(!data.midi||!t.layout)continue;
    editable.push(i);$('part').add(new Option(t.label,i))
  }
  if(!editable.length)return;
  $('edit').hidden=false;$('edit').onclick=()=>showEditor($('editor').hidden);
  $('hideEditor').onclick=()=>showEditor(false);
  $('part').onchange=e=>choosePart(Number(e.target.value),true);
  $('compareTrack').onclick=()=>{
    if(!selected.has(currentPart))choose([currentPart]);
    return switchSource(currentPart)
  };
  $('review').hidden=!review.length;$('review').onclick=nextReview;
  $('roll').onclick=hitRoll;
  $('fields').onsubmit=e=>{e.preventDefault();applyEdit('change')};
  $('addNote').onclick=()=>{if($('fields').reportValidity())applyEdit('add')};
  $('removeNote').onclick=()=>applyEdit('remove');
  $('pedal').onclick=()=>applyEdit('pedal');
  $('undo').onclick=undoEdit;
  $('keyNum').oninput=e=>{
    if(e.target.validity.valid)$('noteLabel').textContent=noteName(part(),Number(e.target.value))
  };
  if(data.gridMidi){
    $('aligned').hidden=false;
    $('gridHint').textContent='导入此版时，将全部 FLAC 起点设到 '+info.audioOffset.toFixed(6)+' 秒。';
    $('gridSave').onclick=()=>saveMidi(true)
  }
}

// 主轨按半音显示，下方最多三轨展示同一段的演奏，点击任意轨可切换。
function drawRoll(now,force=false){
  const canvas=$('roll'),t=part();
  if(!t)return;
  const width=canvas.clientWidth;
  if(!force&&view&&now>=view.a&&now<view.b&&view.width===width){
    $('rollWrap').style.setProperty('--head',view.x(now)+'px');return
  }
  const [g,w,h]=setupCanvas(canvas);
  const windowLength=Math.min(D,Math.max(2,Math.min(8,beat*barBeats*2)));
  const a=loop&&loop[1]-loop[0]<=8?loop[0]:clamp(now-.2*windowLength,0,D-windowLength);
  const b=loop&&loop[1]-loop[0]<=8?loop[1]:a+windowLength;
  const left=w<500?65:94,x=s=>left+(s-a)/(b-a)*(w-left),boxes=[];
  const visible=n=>n[0]<b&&n[0]+n[1]>a;
  const others=editable.filter(i=>i!==currentPart&&T[i].notes.some(visible));
  others.sort((i,j)=>Number(selected.has(j))-Number(selected.has(i)));
  const lanes=[currentPart,...others.slice(0,3)],sub=26,main=h-sub*(lanes.length-1);
  g.font='11px -apple-system, sans-serif';g.textBaseline='middle';
  g.fillStyle='#a8afb7';g.fillText(a.toFixed(2)+' s',9,12);
  for(let j=0;j<lanes.length;j++){
    const i=lanes[j],track=T[i],events=track.notes.filter(visible);
    const top=j?main+(j-1)*sub:22,height=j?sub:main-22;
    const pitches=events.map(n=>n[2]),center=pitches.length?Math.round((Math.max(...pitches)+Math.min(...pitches))/2):track.mid;
    const hi=Math.max(center+(j?2:6),...pitches),lo=Math.min(center-(j?2:6),...pitches);
    const unit=height/(hi-lo+1);
    g.fillStyle='#2c3337';g.fillRect(0,top,w,1);
    g.fillStyle=track.color;g.fillText(track.label,8,top+height/2,left-15);
    if(!j)for(let p=lo;p<=hi;p++){
      const y=top+(hi-p)*unit;
      g.fillStyle=[1,3,6,8,10].includes(p%12)?'#161b1e':'#202528';g.fillRect(left,y,w-left,unit-.4)
    }
    for(const note of events){
      const [s,d,p,v]=note,l=Math.max(left,x(s)),r=Math.min(w,Math.max(l+3,x(s+d)-.6));
      const y=top+(hi-p)*unit,hh=Math.max(2,unit-.7);
      g.globalAlpha=note===chosen?1:.42+.5*v/127;
      g.fillStyle=note===chosen?'white':track.color;g.fillRect(l,y,r-l,hh);
      g.globalAlpha=1;
      if(!j&&unit>=11&&r-l>26){g.fillStyle='#101718';g.fillText(noteName(track,p),l+3,y+hh/2,r-l-6)}
      boxes.push({i,note,l,r,y,hh})
    }
  }
  let last=0;
  const mark=(sec,strong)=>{
    if(sec<a||sec>b)return;
    const u=x(sec);
    g.fillStyle=strong?'#b6cbce55':'#b6cbce22';g.fillRect(u,22,1,h);
    if(u-last>44&&w-u>=32){
      g.fillStyle='#b6bfc2';g.fillText(sec.toFixed(2),u+2,12);last=u
    }
  };
  if(beats.length)beats.forEach(s=>mark(s,false));
  else for(let s=Math.ceil(a/beat)*beat;s<b;s+=beat)mark(s,false);
  downbeats.forEach(s=>mark(s,true));
  for(const [start,end] of t.pedals){
    if(end<=a||start>=b)continue;
    g.fillStyle='#c3fa92';g.fillRect(x(Math.max(start,a)),main-3,x(Math.min(end,b))-x(Math.max(start,a)),2)
  }
  view={a,b,x,width,left,boxes};
  $('rollWrap').style.setProperty('--head',x(now)+'px')
}
function hitRoll(e){
  const r=$('roll').getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
  const hit=view.boxes.findLast(b=>x>=b.l&&x<=b.r&&y>=b.y-1&&y<=b.y+b.hh+1);
  if(hit){
    if(hit.i!==currentPart)choosePart(hit.i);
    selectNote(hit.note);frame(true)
  }else if(x>=view.left){
    const sec=view.a+(x-view.left)/(r.width-view.left)*(view.b-view.a);
    seek(sec);selectNote(null);frame(true)
  }
}

function snapshot(t){
  return {notes:t.notes,curves:t.curves,expression:t.expression,pedals:t.pedals}
}
function edited(){
  $('full').disabled=!T.some(track=>track.notes?.length);
  $('instrumental').disabled=!scoreIds(true).length;
  if(playing||loading)start(at());else refresh()
}
function applyEdit(action){
  const t=part(),before=snapshot(t),old=chosen;
  let next=old;
  try{
    if(action==='pedal'){
      if(!loop)return;
      const [left,right]=loop;
      t.pedals=t.pedals.some(([a,b])=>a<right&&b>left)?
        t.pedals.flatMap(([a,b])=>[[a,Math.min(b,left)],[Math.max(a,right),b]].filter(([s,e])=>s<e)):
        [...t.pedals,[...loop]].sort((a,b)=>a[0]-b[0])
    }else{
      const add=action==='add',remove=action==='remove';
      if(!add&&!old)return;
      let [s,d,p,v]=['onset','length','keyNum','velocity'].map(id=>$(id).valueAsNumber);
      // 输入框只显示毫秒。没有修改的时间必须保留原始精度，否则相邻连音会相交。
      if(!add){
        if(s===Number(old[0].toFixed(3)))s=old[0];
        if(d===Number(old[1].toFixed(3)))d=old[1]
      }
      const remaining=t.notes.filter(n=>add||n!==old);
      next=null;
      if(!remove){
        if(!(s>=0&&d>0&&s+d<=D+.0005&&Number.isInteger(p)&&p>=0&&p<=127&&Number.isInteger(v)&&v>=1&&v<=127))
          throw Error('请核对音高、力度和时长，音符不能超出曲尾。');
        if(isDrum(t)&&!({kick:[36],snare:[38,41,45,48,63,64],hats:[42,46,54]})[t.id]?.includes(p))
          throw Error('请用本鼓轨对应的 GM 鼓号。底鼓 36，军鼓与通鼓 38 / 41 / 45 / 48 / 63 / 64，镲和铃鼓 42 / 46 / 54。');
        const overlaps=([a,b])=>s<a+b-.00001&&s+d>a+.00001;
        if(remaining.some(n=>n[2]===p&&overlaps(n)))
          throw Error('同一音高已有重叠音符，请缩短时长或移动起点。');
        if(t.expression?.length&&remaining.some(n=>overlaps(n)&&[n,...(old&&!add?[old]:[])].some(
          ([a,b])=>t.expression.some(([time])=>time>=a&&time<=a+b+1e-7))))
          throw Error('长音表情会影响同轨的其他音，请避开重叠。');
        next=[s,Math.min(d,D-s),p,v];remaining.push(next)
      }
      t.notes=remaining.sort((a,b)=>a[0]-b[0]||a[2]-b[2]);
      if(!add){
        const scale=time=>s+(time-old[0])*d/old[1];
        const points=t.curves?.get(noteId(old));
        if(points){
          t.curves=new Map(t.curves);t.curves.delete(noteId(old));
          if(next)t.curves.set(noteId(next),points.map(([time,c])=>[scale(time),c]))
        }
        if(t.expression?.length){
          const inside=time=>time>=old[0]&&time<=old[0]+old[1]+1e-7;
          t.expression=t.expression.flatMap(([time,k,value])=>inside(time)?
            next?[[scale(time),k,value]]:[]:[[time,k,value]]).sort((a,b)=>a[0]-b[0])
        }
      }
      // 弯音没有独立通道时拒绝冲突修改，防止另一声部跟着走音。
      encodePart(t,midiClock(0))
    }
  }catch(e){
    Object.assign(t,before);notice(e.message,true);return
  }
  edits.push({i:currentPart,before,old});
  selectNote(next);edited();
  notice('修改已应用。保存修改版 MIDI 后可导入编曲软件。')
}
function undoEdit(){
  const change=edits.pop();
  if(!change)return;
  const {i,before,old}=change;
  Object.assign(T[i],before);choosePart(i);selectNote(old);edited();
  notice('已撤销上一步。')
}

// 编辑只替换改动过的 MTrk 块，沿用 Python 的 960 PPQ、整数微秒速度和同刻事件次序。
function rounded(x){
  const n=Math.floor(x);
  return x-n===.5?n+(n%2):Math.round(x)
}
function midiClock(shift,tempo=tempoMap){
  const segments=[];
  for(const [time,rate] of tempo.length?tempo:[[0,info.midiBpm||bpm||120]]){
    const last=segments.at(-1),steps=last?rounded((time-last.time)*last.rate):0;
    segments.push({time:last?last.time+steps/last.rate:0,start:(last?.start||0)+steps,
      rate:960000000/rounded(60000000/rate)})
  }
  return sec=>{
    const s=segments.findLast(e=>sec>=e.time);
    return shift+s.start+rounded((sec-s.time)*s.rate)
  }
}
function vlq(value){
  const out=[value&127];
  while(value>=128){value>>>=7;out.unshift(128|(value&127))}
  return out
}
function encodePart(t,tick){
  const {channel,spare,port}=t.layout;
  const events=[],bent=new Set(),until=new Map(),name=new TextEncoder().encode(t.id);
  const write=(time,order,...msg)=>events.push({time,order,msg});
  write(0,0,255,3,...vlq(name.length),...name);
  if(port!==null)write(0,0,255,33,1,port);
  const notes=t.notes.map(n=>({n,a:tick(n[0]),b:Math.max(tick(n[0])+1,tick(n[0]+n[1]))}));
  const next=new Map();
  for(let i=notes.length-1;i>=0;i--){
    const e=notes[i],p=e.n[2];
    if(next.has(p))e.b=Math.min(e.b,next.get(p));
    if(e.b<=e.a)throw Error('两个同音的起点过近。');
    next.set(p,e.a)
  }
  let end=0;
  notes.forEach(({n,a,b},i)=>{
    let ch=channel;
    const curve=t.curves?.get(noteId(n));
    if(curve?.length){
      if(a<end||notes[i+1]?.a<b){
        ch=spare.find(c=>(until.get(c)??0)<=a);
        if(ch==null)throw Error('弯音与其他音重叠且没有独立通道，请移开或缩短。');
        until.set(ch,b)
      }
      bent.add(ch);
      const points=new Map(curve.map(([sec,c])=>[tick(sec),c]));
      for(const [pos,cents] of points)if(pos<b){
        const value=clamp(rounded(8192+cents*8192/200),0,16383);
        write(pos,10,224|ch,value&127,value>>7)
      }
      write(b,9,224|ch,0,64)
    }
    write(a,11,144|ch,n[2],n[3]);write(b,8,128|ch,n[2],0);end=Math.max(end,b)
  });
  if(channel!==9)for(const ch of new Set([channel,...bent])){
    write(0,1,192|ch,t.program??0);
    if(bent.has(ch))[[101,0],[100,0],[6,2],[38,0],[101,127],[100,127]].forEach(([cc,v],i)=>write(0,2+i,176|ch,cc,v));
    for(const [,cc,v] of t.controls||[])if(cc===7||cc===10)write(0,8,176|ch,cc,v);
    for(const [s,cc,v] of t.expression||[])write(tick(s),8,176|ch,cc,v);
    for(const [s,e] of t.pedals){
      write(tick(s),7,176|ch,64,127);write(tick(e),6,176|ch,64,0)
    }
  }
  const track=[];let last=0;
  for(const {time,msg} of events.sort((a,b)=>a.time-b.time||a.order-b.order)){
    track.push(...vlq(time-last),...msg);last=time
  }
  track.push(0,255,47,0);
  const out=new Uint8Array(track.length+8);
  out.set([77,84,114,107]);new DataView(out.buffer).setUint32(4,track.length);out.set(track,8);
  return out
}
function midiBytes(grid=false,instrumental=false){
  const source=bytes(grid?data.gridMidi:data.midi);
  if(!edits.length&&!instrumental)return source;
  const omitted=new Set(instrumental?T.filter(t=>isVoice(t)&&t.layout).map(t=>t.layout.track):[]);
  const tick=midiClock(grid?data.shiftTicks:0,grid&&info.gridTempoMap?.length?info.gridTempoMap:tempoMap);
  const changed=new Map(),reader=new DataView(source.buffer,source.byteOffset,source.byteLength);
  for(const i of new Set(edits.map(e=>e.i))){
    if(!omitted.has(T[i].layout.track))changed.set(T[i].layout.track,encodePart(T[i],tick))
  }
  const chunks=[source.subarray(0,14)];
  for(let j=0,a=14;a<source.length;j++){
    const b=a+8+reader.getUint32(a+4);
    if(!omitted.has(j))chunks.push(changed.get(j)??source.subarray(a,b));
    a=b
  }
  const out=new Uint8Array(chunks.reduce((sum,c)=>sum+c.length,0));
  let offset=0;
  for(const chunk of chunks){out.set(chunk,offset);offset+=chunk.length}
  new DataView(out.buffer).setUint16(10,chunks.length-1);
  return out
}
function saveMidi(grid){
  try{
    const instrumental=!grid&&$('midi').dataset.instrumental==='true';
    const url=URL.createObjectURL(new Blob([midiBytes(grid,instrumental)],{type:'audio/midi'}));
    const a=document.createElement('a');a.href=url;
    a.download=(demo?'重建曲谱':grid?'小节对齐':instrumental?'伴奏':'估算音符')+(edits.length?' · 修改版':'')+'.mid';
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000)
  }catch(e){$('hint').textContent='保存失败。'+e.message}
}
