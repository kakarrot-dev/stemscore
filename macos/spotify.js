// 由本机的对照启动器加载。播放与分轨互斥，客户端仅返回曲目匹配状态和时间。
(() => {
  const button=document.createElement('button');
  button.id='compare';
  $('basis').insertBefore(button,$('spotify'));
  const transport=['loadTracks','ab','offset','home','loop','master','imports','speed'];
  const localPlay=$('play').onclick,localSeek=$('seek').oninput;
  let active=false,busy=false,running=false,dragging=false,last=0,timer,requestId=0;

  function controls(){
    button.textContent=busy?'连接中…':active?'回到分轨':'听 Spotify 原曲';
    button.setAttribute('aria-busy',String(busy));
    press(button,active);
    for(const id of transport)if($(id))$(id).disabled=active;
    for(const el of document.querySelectorAll('#rack,#sets,#cues'))el.inert=active;
    $('play').onclick=active?()=>control(running?'pause':'play'):localPlay;
    $('seek').oninput=active?()=>{dragging=true;position=Number($('seek').value);frame(true)}:localSeek;
    $('seek').onchange=active?()=>{dragging=false;control('seek',position)}:null;
    if(active){
      $('play').innerHTML=icon(running?'pause':'play',21);
      $('play').setAttribute('aria-label',running?'暂停原曲':'播放原曲');
      $('mode').textContent='Spotify · 完整混音';
    }else refresh()
  }
  function leave(message){
    requestId++;clearTimeout(timer);
    active=busy=dragging=running=false;
    $('hint').textContent=message;
    controls()
  }
  function draw(){
    if(!active)return;
    if(running&&!dragging&&!busy){
      const now=performance.now();
      position=clamp(position+(now-last)/1000,0,D);last=now;
      frame()
    }
    requestAnimationFrame(draw)
  }
  async function control(action,point,back=false){
    if(busy)return;
    clearTimeout(timer);
    const polling=action==='state',job=++requestId;
    if(!polling){busy=true;controls()}
    try{
      const response=await (polling?fetch('/api/state'):fetch('/api/control',{
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action,position:point})
      }));
      const value=await response.json();
      if(job!==requestId)return;
      if(!value.ok)throw Error(value.error);
      if(!value.match)return leave('Spotify 已切换歌曲，分轨已暂停。');
      if(!dragging)position=clamp(value.position,0,D);
      running=value.playing;last=performance.now();busy=false;
      if(back){
        leave('');
        await start(position);
        return
      }
      controls();frame(true);
      timer=setTimeout(()=>control('state'),700)
    }catch(e){
      if(job===requestId)leave('对照已停止。请确认 Spotify 播放状态。'+e.message)
    }
  }
  button.onclick=()=>{
    if(busy)return;
    if(active){control('pause',undefined,true);return}
    pause();loop=null;refresh();active=true;
    $('hint').textContent='原曲由 Spotify 播放。点「回到分轨」从当前位置继续独听或合奏。';
    control('play',position);requestAnimationFrame(draw)
  };
  document.addEventListener('keydown',e=>{
    if(!active||$('help').open||e.target.matches('input'))return;
    if(e.code==='Space'||e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();e.stopImmediatePropagation();
      if(e.repeat)return;
      if(e.code==='Space')control(running?'pause':'play');
      else control('seek',clamp(position+(e.key==='ArrowLeft'?-5:5),0,D))
    }
  },true);
  controls()
})();
