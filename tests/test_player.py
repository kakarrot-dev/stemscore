"""用本机 Chrome 和自制音频验证离线试听页，无需浏览器驱动。"""
from pathlib import Path
import base64
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import mido
import soundfile as sf

import split
import study
from transcribe import write_midi


CHROME = (shutil.which('google-chrome') or shutil.which('chromium')
          or '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')


def editor_page(root):
    t = np.arange(4*44100)/44100
    samples = .25 * np.sin(2*np.pi*220*t)
    sf.write(root / 'tone.flac', samples, 44100)
    notes = {'guitar': [[.25, 1., 69, 110], [.5, .5, 64, 75]],
             'piano': [[.25, .6, 60, 98], [1.1, .5, 62, 80]],
             'kick': [[.25, .1, 36, 100]], 'electric-guitar': [[1.51248, .25136, 72, 75]]}
    layout = {}
    controls = {'guitar': [[0, 10, 92], [0, 7, 86]], 'piano': [[0, 7, 105]]}
    tempo = [[0, 120], [1, 60]]
    opts = dict(tempo_map=tempo, meter=[4, 4], cues=[[.25, 'A 段']], controls=controls,
                bends={'guitar': [[.25, 69, [[.25, 0], [.75, 100]]]]},
                programs={'electric-guitar': 27})
    bends = write_midi(root/'notes.mid', notes, 120, layout=layout, **opts)
    grid_tempo = [[0, 120], [1, 90], [2.1, 105]]
    write_midi(root/'grid.mid', notes, 120, shift=3360, **{**opts, 'tempo_map': grid_tempo})
    tracks = []
    for k, title in {**split.labels, 'electric-guitar': '电吉他'}.items():
        track = dict(id=k, label=title, file='tone.flac', notes=notes.get(k, []), mid=60,
                     layout=layout.get(k), controls=controls.get(k, []), bends=bends.get(k),
                     **split.peaks(samples[None]))
        if k == 'electric-guitar':
            track.update(parent='guitar', program=27)
        if k == 'guitar':
            track.update(program=24)
        tracks.append(track)
    info = dict(bpm=120, tempoMap=tempo, gridTempoMap=grid_tempo, meter=[4, 4],
                residual=['guitar'], audioOffset=1.75,
                review=[[.25, 'piano', '跨轨同音']], key='C 大调')
    study.make_page(root, '四拍练习', dict(duration=4, tracks=tracks, analysis=info,
                    midi=base64.b64encode((root/'notes.mid').read_bytes()).decode(),
                    gridMidi=base64.b64encode((root/'grid.mid').read_bytes()).decode(),
                    shiftTicks=3360, cues=opts['cues']))
    return root/'分轨试听.html'


@unittest.skipUnless(Path(CHROME).is_file(), '需要安装 Chrome 或 Chromium')
class PlayerTests(unittest.TestCase):
    def check_page(self, page, assertions, *, width=None):
        probe = """
<script>
async function test(){
  function check(ok,msg){if(!ok)throw Error(msg)}
""" + assertions + """
}
// 虚拟时间可能先于音频线程耗尽。解码和渲染完成前，定时让浏览器处理回调。
const waiting=setInterval(()=>{},5);
test().then(()=>document.body.dataset.result='ok')
      .catch(e=>document.body.dataset.result=e.message)
      .finally(()=>clearInterval(waiting));
</script>"""
        page.write_text(page.read_text().replace('</body>', probe + '</body>'))
        result = subprocess.run([
            CHROME, '--headless', '--disable-background-networking', '--no-first-run',
            '--mute-audio', '--autoplay-policy=no-user-gesture-required',
            *([f'--window-size={width},800'] if width else []),
            f'--user-data-dir={page.parent / "profile"}', '--virtual-time-budget=60000',
            '--dump-dom', page.as_uri(),
        ], timeout=30, check=True, capture_output=True, text=True)
        outcome = re.search(r'<body data-result="([^"]*)"', result.stdout)
        self.assertIsNotNone(outcome, '浏览器未完成试听测试')
        self.assertEqual(outcome[1], 'ok')
        return result.stdout

    def test_mix_player(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(3*44100)/44100
            def track(key, y):
                sf.write(root / (key+'.flac'), y, 44100)
                return dict(id=key, label=key, file=key+'.flac', **split.peaks(y[None]))

            a = .15*np.sin(2*np.pi*220*t)
            b = .15*np.sin(2*np.pi*330*t)
            tracks = [track('vocals', a*(t>1.5)), track('piano', a), track('bass', b)]
            backing = track('accompaniment', a+b)
            split.make_page(root, '试听', dict(tracks=tracks, backing=backing, duration=3))
            self.check_page(root / '分轨试听.html', """
  check(selected.size===3&&rows.length===3,'原曲应全选');
  check(!document.querySelector('.family'),'无分组信息时应平铺');
  await preset('vocals');
  check(playing&&position>1&&live.length===1&&live[0].i===0,'首次独听人声未略过静音');
  await preset('backing');
  check(playing&&live.length===1&&live[0].i===backingIndex,'伴奏叠放');
  await seek(.8);
  await combine(1);
  check(live.length===1&&live[0].i===2&&Math.abs(position-.8)<.1,'取消钢琴后错位');
  await combine(0);
  check(live.length===2&&live.every(x=>x.i===0||x.i===2),'人声与贝斯组合失败');
  await solo(1);
  check(live.length===1&&live[0].i===1&&rows[1].mix.checked,'独听失败');
  await preset('original');
  check(live.length===2&&live.some(x=>x.i===0)&&live.some(x=>x.i===backingIndex),'原曲音源错误');
  rows[1].volume.value=50;await changeVolume(1);
  check(live.length===3&&live.every(x=>x.i!==backingIndex)&&rows[1].gain===.5,'调整单轨音量后仍有伴奏');
  await Promise.all([preset('original'),solo(2),preset('vocals')]);
  check(live.length===1&&live[0].i===0&&rows[0].mix.checked,'快速切换后旧音源仍在播放');
  pause()
""")
            for parts, source, disabled in [(tracks[:1], None, 'backing'), (tracks[1:], backing, 'vocals')]:
                split.make_page(root, '单类', dict(tracks=parts, backing=source, duration=3))
                self.check_page(root / '分轨试听.html', f"""
  check($('{disabled}').disabled,'空音源仍可选');
  await preset('original');check(playing&&live.length===1,'单一音源未加载');pause()
""")

    def test_mix_wave_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(4*44100)/44100
            def track(key, audio):
                sf.write(root/(key+'.flac'), audio, 44100)
                return dict(id=key, label=key, file=key+'.flac', **split.peaks(audio[None]))

            tone = .1*np.sin(2*np.pi*220*t)
            tracks = [track('vocals', tone*(t>2)), track('bass', tone)]
            split.make_page(root, '拖选循环', dict(tracks=tracks, backing=track('accompaniment', tone), duration=4))
            self.check_page(root/'分轨试听.html', """
  const waves=[...document.querySelectorAll('.wave')],wave=waves[0],r=wave.getBoundingClientRect();
  const pointer=(type,sec)=>wave['on'+type](new PointerEvent(type,{
    isPrimary:true,pointerId:1,button:0,clientX:r.left+sec/D*r.width
  }));
  // 合成指针未在浏览器中按下，只有原生指针可以请求捕获。
  wave.setPointerCapture=()=>{};
  const looping=(a,b)=>live.length&&live.every(({source})=>
    source.loop&&Math.abs(source.loopStart-a)<.01&&Math.abs(source.loopEnd-b)<.01);
  check($('loop-section').hidden&&$('loop-clear').hidden,'没有听辨标注时出现段落循环');
  pointer('pointerdown',0);await pointer('pointerup',.07);
  check(!loop&&!playing&&$('loop-range').textContent.includes('0.08'),'过短的拖选区间应提示且不启动');
  pointer('pointerdown',3);pointer('pointermove',1);
  check(!playing&&waves.every(w=>Math.abs(parseFloat(getComputedStyle(w,'::before').width)-r.width/2)<1),
    '拖动未在所有波形上预览区间');
  await pointer('pointerup',1);wave.click();
  check(looping(1,3)&&live.length===2&&Math.abs(position-1)<.01&&!$('loop-clear').hidden,'反向拖选未同步循环');
  check(document.documentElement.scrollWidth<=innerWidth&&$('seek').clientWidth>40,'小屏循环控件挤压进度条');
  pointer('pointerdown',1);pointer('pointermove',2);pointer('pointercancel',2);
  check(looping(1,3)&&$('loop-range').textContent==='00:01 – 00:03','取消拖选未恢复原区间');
  started=ctx.currentTime-4.25;
  pause();const pos=position;
  check(Math.abs(pos-1.25)<.1,'多次循环后暂停位置未回绕');
  await $('play').onclick();
  check(looping(1,3)&&position===pos,'暂停后继续丢失循环或位置');
  await solo(1);await combine(0);
  check(live.length===2&&looping(1,3)&&Math.abs(position-pos)<.1,'切换组合丢失循环或位置');
  await preset('backing');
  check(live.length===1&&live[0].i===backingIndex&&looping(1,3),'循环中切回伴奏叠轨或中断');
  await $('loop-clear').onclick();
  check(!loop&&!live[0].source.loop&&Math.abs(position-pos)<.1,'解除循环时错位或仍在循环');
  pointer('pointerdown',-1);await pointer('pointerup',1);
  pause();seek(0);await preset('vocals');
  check(position===0&&looping(0,1),'从零秒独听跳出循环');
  pointer('pointerdown',.5);await pointer('pointerup',.5);
  check(looping(0,1)&&Math.abs(position-.5)<.01,'区内点按不应丢失循环');
  pause();pointer('pointerdown',2);await pointer('pointerup',2);
  check(!playing&&!loop&&Math.abs(position-2)<.01,'暂停后点按区间外未解除循环或意外播放')
""", width=360)

    def test_mix_section_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(2*44100)/44100
            y = .1*np.sin(2*np.pi*220*t)
            sf.write(root/'voice.flac', y, 44100)
            voice = dict(id='vocals', label='人声', file='voice.flac', **split.peaks(y[None]))
            listening = dict(model='GPT-6.3 Astra', tracks={}, mixes=[],
                             sections=[dict(start=0, title='前奏', note='第一段'),
                                       dict(start=.8, title='主歌', note='第二段')])
            split.make_page(root, '段落循环', dict(tracks=[voice], listening=listening, duration=2))
            self.check_page(root/'分轨试听.html', """
  const repeat=$('loop-section'),sections=$('sections').children;
  check(!repeat.hidden&&$('backing').disabled,'纯人声未显示段落循环');
  await repeat.onclick();
  check(playing&&live[0].source.loop&&loop[0]===0&&loop[1]===.8,'段落循环边界不正确');
  await sections[1].onclick();
  check(!loop&&!live[0].source.loop&&!repeat.hidden,'跳转至下一段仍循环旧段落');
  pause();seek(1.2);await repeat.onclick();
  check(position===.8&&live[0].source.loopStart===.8&&live[0].source.loopEnd===D,'末段未循环到曲尾');
  await seek(.2);
  check(!loop&&playing&&!live[0].source.loop,'播放中拖动进度条跳出区间未解除循环');
  await repeat.onclick();pause();await $('loop-clear').onclick();
  check(!playing&&!loop&&$('loop-clear').hidden,'暂停后解除循环意外播放');
  await playLoop(.5,.58);
  check(playing&&loop[0]===.5&&loop[1]===.58,'恰好 80 毫秒的区间应允许循环');
  pause()
""")

    def test_mix_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(3*44100)/44100
            tracks = []
            backing = np.zeros_like(t)
            # 同组不连续，验证重新排列控件后录音索引仍正确。
            for key, family, label, hz in [('vocals', 'vocals', '人声', 330),
                                           ('acoustic-guitar', 'guitar', '木吉他', 220),
                                           ('bass', 'bass', '贝斯', 110),
                                           ('electric-guitar', 'guitar', '电吉他', 440),
                                           ('guitar-rest', 'guitar', '吉他余量', 550),
                                           ('kick', 'drums', '底鼓', 60),
                                           ('snare', 'drums', '军鼓与其他打击乐', 180)]:
                y = .08*np.sin(2*np.pi*hz*t)
                sf.write(root / (key+'.flac'), y, 44100)
                if family != 'vocals':
                    backing += y
                tracks.append(dict(id=key, label=label, file=key+'.flac', family=family,
                                   role='residual' if key=='guitar-rest' else 'part', **split.peaks(y[None])))
            sf.write(root / 'backing.flac', backing, 44100)
            source = dict(id='accompaniment', file='backing.flac', **split.peaks(backing[None]))
            split.make_page(root, '分组试听', dict(tracks=tracks, backing=source, duration=3))
            self.check_page(root/'分轨试听.html', """
  const list=document.querySelectorAll('.family');
  const fold=list[0].querySelector('.fold'),children=list[0].querySelector('.children');
  const mix=list[0].querySelector('.mix'),mute=list[0].querySelector('.mute');
  const soloGroup=list[0].querySelector('.solo');
  const playingIds=()=>live.map(item=>item.i).sort().join(',');
  check(list.length===2&&children.hidden&&$('children-drums').hidden,'多轨组未默认折叠或单轨被分组');
  check(children.children.length===3&&children.lastElementChild===rows[4].el,'组内余量遗漏');
  await preset('original');await seek(.7);
  const before=live[0].source;
  fold.click();
  check(!children.hidden&&fold.getAttribute('aria-expanded')==='true'&&rows[1].canvas.clientWidth>0,'展开失败');
  check(innerWidth<=600&&document.documentElement.scrollWidth<=innerWidth,'小屏横向溢出');
  list[1].querySelector('.fold').click();
  const name=rows[6].el.querySelector('.name');
  check(name.scrollWidth<=name.clientWidth&&name.scrollHeight<=name.clientHeight,'小屏截断长鼓件名');
  fold.click();
  check(playing&&children.hidden&&live[0].source===before&&live.length===2,'折叠重启或叠加音源');
  await mute.onclick();
  check(playingIds()==='0,1,2,3,4,5,6'&&Math.abs(position-.7)<.12,'静音后重复叠放或错位');
  check(live.every(({i,g})=>g.gain.value===([1,3,4].includes(i)?0:1)),'未精确静音整组');
  await soloGroup.onclick();
  check(playingIds()==='1,3,4'&&mix.checked&&mix.disabled&&mute.getAttribute('aria-pressed')==='false','整组独听失败');
  fold.click();
  rows[1].volume.value=45;await changeVolume(1);
  await mute.onclick();await seek(.9);
  check(live.every(({g})=>g.gain.value===0)&&rows[1].gain===.45,'静音丢失或更改音量');
  await mute.onclick();await seek(1);
  check(Math.abs(live[0].g.gain.value-.45)<.001&&live[1].g.gain.value===1,'未恢复子轨音量');
  await combine(2);await mix.onchange();
  check(playingIds()==='2'&&!mix.checked&&!mix.indeterminate,'整组取消影响其他乐器');
  await combine(1);check(mix.indeterminate,'部分选中未显示');
  await mix.onchange();
  check(playingIds()==='1,2,3,4'&&mix.checked&&!mix.indeterminate,'从部分选中恢复整组失败');
  await list[1].querySelector('.solo').onclick();
  check(playingIds()==='5,6'&&!mix.checked,'不同组间独听串轨');
  pause();await mute.onclick();
  check(!playing&&!loading,'暂停时切换静音意外播放');
  await preset('backing');
  check(live.length===1&&live[0].i===backingIndex&&mute.getAttribute('aria-pressed')==='false','伴奏预设未复位');
  pause()
""", width=360)

    def test_listening_sections_and_mixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(3*44100)/44100
            tracks = []
            backing = np.zeros_like(t)
            for key, family, label, hz in [('vocals', 'vocals', '人声', 330),
                                           ('acoustic-guitar', 'guitar', '木吉他', 220),
                                           ('electric-guitar', 'guitar', '电吉他', 440),
                                           ('bass', 'bass', '贝斯', 110)]:
                y = .1*np.sin(2*np.pi*hz*t)
                sf.write(root / (key+'.flac'), y, 44100)
                if family != 'vocals':
                    backing += y
                tracks.append(dict(id=key, label=label, file=key+'.flac', family=family,
                                   role='part', **split.peaks(y[None])))
            sf.write(root / 'backing.flac', backing, 44100)
            source = dict(id='accompaniment', file='backing.flac', **split.peaks(backing[None]))
            listening = dict(
                model='GPT-6.3 Astra',
                sections=[dict(start=0, title='前奏', note='听拨弦'),
                          dict(start=1.2, title='主歌', note='听<b>低音</b>')],
                tracks=dict(bass=dict(note='核对<i>尾音</i>', at=.6, uncertain=True)),
                mixes=[dict(label='吉他 + 贝斯', tracks=['guitar', 'bass']),
                       dict(label='缺轨', tracks=['missing', 'bass'])])
            split.make_page(root, '听辨', dict(tracks=tracks, backing=source, duration=3,
                                                listening=listening))
            self.check_page(root/'分轨试听.html', """
  const sections=$('sections').querySelectorAll('button'),mixes=$('mixes').querySelectorAll('button');
  const note=$('section-note'),bass=rows[3].el;
  const hears=(...ids)=>playing&&live.length===ids.length&&ids.every(i=>live.some(x=>x.i===i));
  check(!$('listening').hidden&&sections.length===2&&sections[1].textContent.includes('主歌'),'段落按钮缺失');
  check(sections[1].textContent.includes('00:01.2')&&bass.querySelector('.uncertain'),'起听位置或存疑提示缺失');
  check(mixes.length===1&&mixes[0].textContent.includes('吉他 + 贝斯'),'未过滤缺轨组合');
  check(bass.querySelector('.track-note').textContent.includes('核对<i>尾音</i>'),'单轨说明未按纯文本显示');
  await sections[1].onclick();
  check(hears(0,backingIndex)&&Math.abs(position-1.2)<.1,'跳转主歌改变了原曲音源或起点');
  check(note.textContent.includes('听<b>低音</b>'),'段落说明未按纯文本显示');
  check(sections[1].getAttribute('aria-current')==='true','未标记当前段落');
  check(innerWidth<=600&&document.documentElement.scrollWidth<=innerWidth,'听辨页小屏横向溢出');
  await mixes[0].onclick();
  check(hears(1,2,3)&&Math.abs(position-1.2)<.1,'快捷组合漏轨、叠放或错位');
  await rows[1].soloButton.onclick();check(hears(1),'快捷组合后无法独听');
  await rows[3].mix.onchange();check(hears(1,3),'快捷组合后无法重新组合');
  pause();await sections[0].onclick();
  check(hears(1,3)&&position===0,'暂停后跳转前奏未保留当前组合');
  pause();await seek(1.8);
  check(!playing&&note.textContent.includes('听<b>低音</b>'),'暂停定位未更新段落或意外播放');
  await bass.querySelector('.listen-focus').onclick();
  check(hears(3)&&Math.abs(position-.6)<.1&&note.textContent.includes('听拨弦'),'单轨定位独听错误');
  await preset('backing');
  check(hears(backingIndex)&&mixes[0].getAttribute('aria-pressed')==='false','回到伴奏仍叠放或选中推荐组合');
  pause()
""", width=360)

    def test_vocal_family_activity_and_cues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(4*44100)/44100
            listening = dict(model='GPT-6.3 Astra',
                             sections=[dict(start=0, title='前奏', note='听贝斯'),
                                       dict(start=1.2, title='合唱<b>', note='核对和声')],
                             tracks={'vocals': dict(at=1.2, note='整组说明'),
                                     'lead-vocal': dict(at=1.5, note='主唱说明', uncertain=True)},
                             mixes=[dict(label='人声与贝斯', tracks=['vocals', 'bass'])])
            tracks = []
            for key, label, hz, gain in [('lead-vocal', '主唱', 440, .2),
                                         ('back-vocal', '和声人声', 330, .02),
                                         ('vocal-remainder', '其余人声', 540, .001),
                                         ('bass', '贝斯', 110, .1)]:
                y = np.tile(gain*np.sin(2*np.pi*hz*t)*(t >= (0 if key=='bass' else 1.2)), (2, 1))
                file = key+'.flac'
                sf.write(root/file, y.T, 44100, subtype='PCM_24')
                tracks.append(dict(id=key, family=split.track_family(key), label=label, file=file,
                                   role='residual' if key=='vocal-remainder' else 'part',
                                   activity=split.activity(y, listening['sections']), **split.peaks(y)))
            source = dict(id='accompaniment', file='bass.flac')
            split.make_page(root, '合唱', dict(tracks=tracks, backing=source, duration=4, listening=listening))
            self.check_page(root/'分轨试听.html', """
  const hears=(...ids)=>playing&&live.length===ids.length&&ids.every(i=>live.some(x=>x.i===i));
  const voicesRow=$('children-vocals').previousElementSibling;
  check(rows[2].el.querySelector('label').title.includes('主唱与和声'),'其余人声提示未说明人声余量');
  await preset('vocals');
  check(hears(0,1,2)&&position>1&&position<1.2,'拆开人声后首次播放未跳过静音前奏');
  check(voicesRow.querySelector('.track-note').textContent==='整组说明','丢失人声整组听辨');
  await voicesRow.querySelector('.listen-focus').onclick();
  check(hears(0,1,2)&&position===1.2,'人声总轨定位未包括全部子轨');
  const cues=rows[0].el.querySelectorAll('.listen-focus');
  check(cues.length===2&&cues[0].textContent.includes('听辨推荐')&&cues[1].textContent.includes('较响片段'),'听辨与实测位置未区分');
  await cues[1].onclick();check(hears(0)&&position===T[0].at,'较响片段未按实测定位');
  await cues[0].onclick();check(hears(0)&&position===1.5,'听辨定位被覆盖');
  await $('mixes').firstElementChild.onclick();check(hears(0,1,2,3),'人声推荐组合未包含所有子轨');
  await preset('original');check(hears(0,1,2,backingIndex),'原曲重复叠放或漏掉人声');
  const source=live[0].source;
  $('activity').open=true;await new Promise(resolve=>$('activity').addEventListener('toggle',resolve,{once:true}));
  const levels=$('levels'),cell=(i,j)=>levels.tBodies[0].rows[i].cells[j+1].firstChild;
  check(live[0].source===source&&levels.tBodies[0].rows.length===4,'开关活动表导致重播或出现未展示的总轨');
  check(levels.tHead.textContent.includes('合唱<b>')&&!levels.querySelector('b'),'标题没有按纯文本展示');
  check(cell(0,0).textContent==='—'&&cell(0,1).textContent==='-17'&&cell(1,1).textContent==='-37','段落电平错误');
  check(levels.tBodies[0].rows[0].cells[0].textContent.includes('待核'),'音色存疑标记缺失');
  $('floor').value=-30;$('floor').oninput();
  check(cell(1,1).textContent==='—'&&live[0].source===source,'显示门限改变声音或未隐藏弱区间');
  await cell(1,1).onclick();check(hears(1)&&position===1.2,'从格子独听错误');
  await $('loop-section').onclick();
  $('cell-action').value='add';await cell(3,1).onclick();
  check(hears(1,3)&&loop[0]===1.2&&loop[1]===4,'加入当前组合后丢失和声或循环');
  await levels.tHead.querySelector('button').onclick();
  check(hears(1,3)&&!loop&&position===0,'按列跳转未保留组合或解除旧循环');
  pause();$('interval').value='1';$('interval').onchange();
  check(!playing&&levels.tHead.rows[0].cells.length===5&&cell(3,0).textContent==='-23','按时间显示强弱错误');
  check(document.documentElement.scrollWidth<=innerWidth,'活动表小屏外溢');
  const arrow=new KeyboardEvent('keydown',{key:'ArrowRight',code:'ArrowRight',bubbles:true,cancelable:true});
  $('interval').dispatchEvent(arrow);
  const space=new KeyboardEvent('keydown',{code:'Space',bubbles:true,cancelable:true});
  $('activity').querySelector('summary').dispatchEvent(space);
  check(!playing&&!loading&&!arrow.defaultPrevented&&!space.defaultPrevented,'播放快捷键拦截折叠或下拉选择');
  await preset('original');await cell(3,1).onclick();
  check(hears(0,1,2,backingIndex),'重复加入已选轨导致伴奏意外拆分');
  await voicesRow.querySelector('.mute').onclick();
  await cell(1,1).onclick();check(hears(1,3),'加入和声唤醒了整组静音的其他人声');
  await preset('vocals');check(hears(0,1,2),'人声预设没恢复子轨');
  await preset('backing');check(hears(backingIndex),'人声与伴奏重复');
  pause()
""", width=360)

    def test_activity_without_listening_and_long_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            y = np.zeros((2, 4*44100), dtype='f')
            y[:, 2*44100:] = .1*np.sin(np.arange(2*44100)*.2)
            sf.write(root/'voice.flac', y.T, 44100)
            track = dict(id='vocals', label='人声', file='voice.flac',
                         activity=split.activity(y, None), **split.peaks(y))
            split.make_page(root, '独唱', dict(tracks=[track], duration=4))
            self.check_page(root/'分轨试听.html', """
  check(!$('activity').hidden&&$('listening').hidden,'无标注页面的区间不可用');
  const cue=rows[0].el.querySelector('.listen-auto');
  await cue.onclick();check(playing&&position===T[0].at&&position>1.8,'无标注时未找到较响片段');
  pause();$('activity').open=true;await new Promise(resolve=>$('activity').addEventListener('toggle',resolve,{once:true}));
  check($('levels').tHead.textContent.includes('00:00.25'),'短片段时间精度不足');
  await seek(2.2);check($('levels').querySelector('[aria-current=true]').textContent==='00:02','活动表未跟随暂停定位')
""")
            # 仅检验 20 分钟上限的表格，不创建和解码长录音。
            track['activity']['db'] = [-50.] * 4800
            split.make_page(root, '长曲', dict(tracks=[track], duration=1200))
            self.check_page(root/'分轨试听.html', """
  $('activity').open=true;await new Promise(resolve=>$('activity').addEventListener('toggle',resolve,{once:true}));
  const cells=$('levels').querySelectorAll('td button');
  check(cells.length===40&&cells[39].textContent==='-50'&&!ctx,'长曲未分段或意外解码')
""")
            sections = [dict(start=i*9, title=f'段落{i+1}', note='听人声') for i in range(121)]
            listening = dict(sections=sections, model='GPT-6.3 Astra', tracks={}, mixes=[])
            track['activity']['sections'] = [-60.] * 120 + [-25.]
            split.make_page(root, '长曲', dict(tracks=[track], listening=listening, duration=1200))
            self.check_page(root/'分轨试听.html', """
  $('activity').open=true;await new Promise(resolve=>$('activity').addEventListener('toggle',resolve,{once:true}));
  check($('levels').querySelectorAll('td').length===120,'段落过多未分页');
  $('interval').selectedIndex=1;$('interval').onchange();
  check($('levels').querySelectorAll('td').length===1&&$('levels').querySelector('td').textContent==='-25','跨页电平错位');
  await seek(1082);check($('levels').querySelector('[aria-current=true]').textContent.includes('段落121'),'跨页段落错位')
""")

    def test_mix_five_drum_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.arange(3*44100)/44100
            backing = np.zeros_like(t)
            tracks = []
            # 每件使用不同频率，独听时还要核对实际解码的录音。
            for i, (key, label) in enumerate([('vocals', '人声'), ('bass', '贝斯'),
                                               ('kick', '底鼓'), ('snare', '军鼓'), ('toms', '通鼓'),
                                               ('hats', '踩镲'), ('percussion', '其他打击乐')]):
                y = .1*np.sin(2*np.pi*(i+1)*100*t)
                sf.write(root / (key+'.flac'), y, 44100, subtype='PCM_24')
                if key != 'vocals':
                    backing += y
                family = key if key in ('vocals', 'bass') else 'drums'
                tracks.append(dict(id=key, label=label, file=key+'.flac', family=family,
                                   role='residual' if key == 'percussion' else 'part', **split.peaks(y[None])))
            sf.write(root / 'backing.flac', backing, 44100, subtype='PCM_24')
            source = dict(id='accompaniment', file='backing.flac', **split.peaks(backing[None]))
            split.make_page(root, '鼓组试听', dict(tracks=tracks, backing=source, duration=3))
            self.check_page(root/'分轨试听.html', """
  const keys=['kick','snare','toms','hats','percussion'];
  const index=key=>T.findIndex(track=>track.id===key);
  const row=key=>rows[index(key)];
  const hears=(...keys)=>live.length===keys.length&&keys.every(key=>live.some(x=>x.i===index(key)));
  const kit=$('children-drums'),group=kit.closest('.family');
  const fold=group.querySelector('.fold'),soloKit=group.querySelector('.solo'),mute=group.querySelector('.mute');
  check(kit.hidden&&kit.children.length===5,'鼓组未折叠或鼓件数不符');
  fold.click();
  check([...kit.querySelectorAll('.name')].map(n=>n.textContent).join('、')==='底鼓、军鼓、通鼓、踩镲、其他打击乐','鼓件标注错误');
  check(row('percussion').el.querySelector('label').title.includes('铃鼓'),'其他打击乐范围未说明');
  await soloKit.onclick();
  check(hears(...keys)&&group.querySelector('.mix').checked,'整组独听不完整或叠放合轨');
  for(const key of keys){
    await row(key).soloButton.onclick();
    check(hears(key)&&row(key).mix.checked&&group.querySelector('.mix').indeterminate,'鼓件独听失败 '+key);
    const actual=live[0].source.buffer.getChannelData(0)[6];
    const expected=.1*Math.sin(2*Math.PI*(index(key)+1)*100*6/44100);
    check(Math.abs(actual-expected)<1e-6,'鼓件与录音错配 '+key)
  }
  await row('kick').soloButton.onclick();
  await seek(.8);await row('bass').mix.onchange();
  check(hears('kick','bass')&&Math.abs(position-.8)<.1,'底鼓与贝斯组合错位');
  row('kick').volume.value=35;await row('kick').volume.oninput();
  await mute.onclick();await seek(1.1);
  const level=key=>live.find(x=>x.i===index(key)).g.gain.value;
  check(hears('kick','bass')&&level('kick')===0&&level('bass')===1,'鼓组静音影响贝斯');
  await mute.onclick();await seek(1.2);
  check(Math.abs(level('kick')-.35)<.001&&level('bass')===1,'解除静音未保留底鼓音量');
  await $('backing').onclick();await seek(1.5);
  await row('snare').mix.onchange();
  check(hears('bass','kick','toms','hats','percussion')&&!row('snare').mix.checked,'去掉军鼓后伴奏不正确');
  check(Math.abs(position-1.5)<.1,'去掉军鼓后播放位置改变');
  await $('backing').onclick();
  check(live.length===1&&live[0].i===backingIndex&&row('snare').mix.checked,'切回伴奏重复叠放鼓件');
  await Promise.all([soloKit.onclick(),row('snare').soloButton.onclick(),row('hats').soloButton.onclick()]);
  check(hears('hats')&&playing&&!loading,'快速独听残留其他鼓件');
  pause()
""")

    def test_backing_is_exclusive_and_instrumental_uses_no_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = editor_page(root)
            obj = json.loads(page.read_text().split('const data=', 1)[1].split(';\n', 1)[0])
            obj['backing'] = dict(obj['tracks'][3], id='accompaniment', label='伴奏')
            obj['tracks'][5]['notes'] = [[.25, .5, 68, 80]]
            obj['tracks'].append(dict(obj['tracks'][5], id='back-vocal', parent='vocals'))
            layout = {}
            write_midi(root/'all.mid', {t['id']: t['notes'] for t in obj['tracks'] if t['notes']},
                       120, layout=layout)
            obj['midi'] = base64.b64encode((root/'all.mid').read_bytes()).decode()
            for track in obj['tracks']:
                track['layout'] = layout.get(track['id'])
            obj['tracks'][1]['controls'].extend([[.3, 64, 127], [1.25, 64, 0]])
            study.make_page(root, '伴奏切换', obj)
            output = self.check_page(page, """
  check(endOfNote(T[1],T[1].notes[0])===1.25,'自动踏板未生效');
  showEditor(true);choosePart(1);setLoop(.6,1,true);$('pedal').click();
  check(T[1].pedals.length===2&&endOfNote(T[1],T[1].notes[0])<1,'踏板局部释放');
  $('undo').click();check(T[1].pedals.length===1,'踏板未能撤销');
  await fullScore();
  check(playing&&live.some(item=>item.i===5),'整曲漏掉导唱');
  const pos=at();await preset(groups[1][1]);
  check(live.length===1&&live[0].i===backingIndex&&!live[0].synth,'没有单独播放伴奏');
  check(!T.some(t=>t.synth)&&loop[0]===.6&&Math.abs(position-pos)<.08,'伴奏沿用合成轨或跳转了进度');
  combine(1);check(!selected.has(backingIndex)&&selected.size===1,'伴奏重复叠放');
  await $('instrumental').onclick();
  check(live.length===4&&live.every(item=>item.synth&&!isVoice(T[item.i])),'误混录音或人声');
  check($('midi').dataset.instrumental==='true','伴奏导出按钮状态错误');
  document.title=btoa(String.fromCharCode(...midiBytes(false,true)));
  await solo(0);
  check(live.length===2&&live.some(item=>item.i===9),'合轨独听遗漏细分轨');
  await switchSource(0);
  check(live.length===1&&!live[0].synth&&live[0].i===0,'切回录音未退出子轨');
  await preset(groups[1][1]);
  await preset(groups[0][1]);
  check(live.length===6&&live.every(item=>item.i<6&&!item.synth),'整曲录音混入伴奏');
  check($('midi').dataset.instrumental==='false','整曲仍在导出伴奏');
  pause()
""")
            midi = base64.b64decode(re.search(r'<title>([^<]+)</title>', output)[1])
            tracks = mido.MidiFile(file=io.BytesIO(midi)).tracks
            self.assertEqual([t.name for t in tracks[1:]], ['guitar', 'piano', 'kick', 'electric-guitar'])

    def test_sample_pitch_tail_and_hat_choke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = editor_page(root)
            obj = json.loads(page.read_text().split('const data=', 1)[1].split(';\n', 1)[0])
            obj['tracks'][1].update(program=0, notes=[[0, .4, 72, 120]])
            obj['tracks'][8]['notes'] = [[.1, .05, 46, 110], [.4, .05, 42, 110]]
            zone = dict(lo=60, hi=60, vlo=1, vhi=127, root=60, gain=1, pan=0, sample='a',
                        loopStart=.1, loopEnd=.2)
            bank = dict(audio={'a': base64.b64encode((root/'tone.flac').read_bytes()).decode()},
                        zones={'piano': [zone,dict(zone, lo=84, hi=84, root=84)],
                               'hats': [dict(zone, lo=p, hi=p, root=p) for p in (42, 46)]})
            study.make_page(root, '采样验证', obj, bank=bank)
            self.check_page(page, """
  ctx=new OfflineAudioContext(1,44100,44100);bus=ctx.createGain();bus.connect(ctx.destination);
  const t=T[1],h=T[8];t.synth=h.synth=true;
  await Promise.all([loadSamples(t),loadSamples(h)]);
  check(sampleBuffers.size===1,'共用采样重复解码');
  check(sampleLayers(t,72,120).length===1,'编辑音符重复叠奏');
  preparePerformance(h);
  check(Math.abs(h.timing.get(h.notes[0]).end-.412)<1e-4,'闭镲未止住开镲');
  playTrack(1,null,0,0);
  const wave=(await ctx.startRendering()).getChannelData(0);
  const segment=wave.slice(4410,13230);
  const crossings=segment.filter((v,i)=>i>0&&v>0&&segment[i-1]<=0).length;
  check(crossings>=87&&crossings<=89,'采样移调错误或退回了振荡器');
  check(wave.slice(18522,21000).some(x=>Math.abs(x)>.02),'钢琴松键后尾音被切掉');
  check(wave.slice(39690).every(x=>x===0),'尾音没有结束')
""")

    def test_edit_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.check_page(editor_page(root), """
  check($('editor').hidden&&!$('edit').hidden,'校谱初始状态');
  $('full').click();
  check(selected.size===4&&[0,1,6,9].every(i=>selected.has(i)&&T[i].synth),'缺少合轨补充音符');
  await switchSource(0);
  check(!selected.has(9)&&!T[0].synth,'切回合轨录音后子轨仍叠放');
  $('edit').click();
  check(view&&view.boxes.length>=4&&chosen[2]===69,'未绘出多轨音符');
  $('keyNum').value=70;$('velocity').value=65;$('onset').value=.375;$('length').value=1.25;
  $('apply').click();
  check(edits.length===1&&part().notes[0][2]===70,$('editMsg').textContent);
  check(part().curves.get('0.375:70')[1][0]===1,'弯音未同步');
  $('addNote').click();
  check(edits.length===1&&$('editMsg').classList.contains('error'),'同键重叠应阻止导出');
  $('removeNote').click();$('undo').click();
  check(edits.length===1&&chosen[2]===70,'无法撤销');
  choosePart(1);setLoop(.2,1.25,true);$('pedal').click();
  check(endOfNote(part(),part().notes[0])===1.25,'踏板未延音');
  $('keyNum').value=67;$('onset').value=2.25;$('length').value=.3;$('addNote').click();
  check(edits.length===3,$('editMsg').textContent);
  document.title=[false,true].map(grid=>btoa(String.fromCharCode(...midiBytes(grid)))).join('|');
  $('review').click();
  check(loop&&currentPart===1&&$('pending').textContent.includes('跨轨'),'定位待听音符');
  pause();
""")
            pair = re.search(r'<title>([^<]+)</title>', output)[1].split('|')
            self.assertEqual(len(pair), 2)
            for name, encoded, shift in zip(('notes.mid', 'grid.mid'), pair, (0, 1.75)):
                raw = mido.MidiFile(root/name)
                midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(encoded)))
                self.assertEqual(midi.tracks[0], raw.tracks[0])
                self.assertEqual(midi.tracks[3:], raw.tracks[3:])
                self.assertEqual(midi.tracks[1].name, 'guitar')
                self.assertEqual([m.value for m in midi.tracks[2] if
                                  m.type == 'control_change' and m.control == 64], [127, 0])
                sec, onset, end, wheel = 0., {}, {}, []
                for msg in midi:
                    sec += msg.time
                    if msg.type == 'note_on':
                        onset[msg.note] = (sec-shift, msg.velocity)
                    if msg.type == 'note_off':
                        end[msg.note] = sec-shift
                    if msg.type == 'pitchwheel' and msg.pitch:
                        wheel.append(sec-shift)
                self.assertEqual(onset[70], (.375, 65))
                self.assertAlmostEqual(end[70], 1.625, delta=.0004)
                self.assertAlmostEqual(onset[67][0], 2.25, delta=.0004)
                self.assertAlmostEqual(wheel[0], 1.)

    def test_slow_playback_and_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_page(editor_page(Path(tmp)), """
  seek(.25);$('loop').click();$('loopSize').value='bar';$('loopSize').onchange();
  check(loop[1]===3.5,'变速小节计算');
  $('from').value=.37;$('to').value=1.59;$('to').onchange();
  check(loop[0]===.37&&loop[1]===1.59&&$('loopSize').value==='free','自由循环');
  $('speed').value='.5';$('speed').onchange();
  check(speed===.5&&position===.37,'慢放改变起点');
  playing=true;started=1;
  check(Math.abs(at(2)-.87)<.00001,'慢放时钟');
  playing=false;loop=null;
  ctx=new OfflineAudioContext(1,22050,44100);bus=ctx.createGain();bus.connect(ctx.destination);
  const audio=await decode(0),track=playTrack(0,audio,0,.2);
  clearTimeout(track.timer);
  const wave=(await ctx.startRendering()).getChannelData(0);
  const crossings=wave.filter((x,i)=>i>0&&x>0&&wave[i-1]<=0).length;
  check(Math.abs(crossings-110)<=2,'慢放音高改变 '+crossings);
  for(const rate of [.5,.75]){
    speed=rate;
    ctx=new OfflineAudioContext(1,30000,44100);bus=ctx.createGain();bus.connect(ctx.destination);
    const tap=ctx.createBuffer(1,44100,44100);
    for(let j=0;j<44;j++)tap.getChannelData(0)[11025+j]=Math.sin(Math.PI*j/44);
    const item=playTrack(0,tap,0,0);
    clearTimeout(item.timer);
    const result=(await ctx.startRendering()).getChannelData(0);
    const hits=[];
    result.forEach((value,j)=>{if(value>.1&&result[j-1]<=.1)hits.push(j)});
    check(hits.length===1&&Math.abs(hits[0]-11025/rate)<88,'慢放重复或错位 '+hits)
  }
""")

    def test_empty_midi_and_timing_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_page(editor_page(Path(tmp)), """
  await fullScore();pause();
  $('edit').click();choosePart(9);$('velocity').value=66;$('apply').click();
  check(chosen[0]===1.51248&&chosen[1]===.25136,'只修改力度也改了时间');
  $('removeNote').click();
  check(!T[9].notes.length&&T[9].synth,'清空 MIDI 自动混回了录音');
  await start(0);check(live.every(t=>t.synth),'整曲中意外出现录音');
  await switchSource(9);pause();
  check(!selected.has(0)&&!T[9].synth,'合轨与细分录音未互斥');
  $('undo').click();
  check(!T[9].synth&&T[9].notes.length===1,'撤销音符修改不应改变音源');
  await fullScore();await preset(groups[0][1]);pause();
  check(selected.size===6&&[...selected].every(i=>!T[i].synth),'没有切回整曲录音');
""")

    def test_variable_tempo_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = np.zeros(20 * 44100, dtype=np.float32)
            sf.write(root / 'silence.flac', samples, 44100)
            waveform = split.peaks(samples[None])
            tracks = [dict(id=key, label=label, file='silence.flac', notes=[], **waveform)
                      for key, label in split.labels.items()]
            # 2 秒处漏检一拍。前 16 拍分别以 120、60、120 BPM 走 8、4、4 拍。
            beats = [0, .5, 1, 1.5, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 8.5, 9, 9.5, 10, 10.5]
            analysis = dict(bpm=120, beats=beats, tempoMap=[[0, 120], [4, 60], [8, 120]],
                            models=['模型甲', '模型乙'])
            study.make_page(root, '变速', dict(duration=20, tracks=tracks, analysis=analysis))
            self.check_page(root / '分轨试听.html', """
  $('loop').click();
  check(loop[1]===10&&beats[16]===10.5,'循环受漏检拍点影响或改动了原始拍点');
  check(loopEnd(1.25)===11.25&&loopEnd(4)===14,'从拍间或变速点开始计拍');
  check(loopEnd(8)===16&&loopEnd(15)===20,'末段循环或曲尾裁剪');
  check($('desc').textContent.includes('主速度 120 BPM'),'变速曲的主速度');
  const help=$('text').textContent;
  check(help.includes('模型甲、模型乙')&&!help.includes('Demucs'),'模型名单未取自解析结果');
""")

    def test_audition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = .1 * np.sin(2 * np.pi * 220 * np.arange(44100) / 44100)
            sf.write(root / 'tone.flac', samples, 44100)
            ids = ['guitar', 'piano', 'bass', 'drums', 'other', 'vocals',
                   'kick', 'snare', 'hats', 'left', 'right']
            tracks = [dict(id=key, label=key, file='tone.flac', mid=60, notes=[],
                           **split.peaks(samples[None])) for key in ids]
            tracks[0].update(notes=[[0, .95, 69, 110]], program=24,
                             bends=[[0, 69, [[0, 0], [.8, 100]]]])
            tracks[6]['notes'] = [[.6, .1, 36, 110]]
            for t in tracks[9:]:
                t.update(parent='guitar', detail='吉他子轨', notes=[[.55, .25, 72, 80]])
            analysis = dict(warnings=['测试提示'], beats=[i * .05 for i in range(17)],
                            downbeats=[0, .2, .4, .6, .8])
            meta = dict(duration=1, tracks=tracks, analysis=analysis)
            study.make_page(root, '试听', meta)
            self.check_page(root / '分轨试听.html', """
  check($('warnings').textContent==='测试提示'&&$('source-1').disabled,'音源和提示');
  check(loopEnd(0)===.8,'未按实测拍点计算循环长度');
  seek(.5);$('loop').click();
  T[0].el('.solo').click();
  check(loop[0]===.5&&position===.5,'独听改变了循环');
  T[1].el('.mix').click();
  await start(.5);
  check(playing,$('hint').textContent);
  const piano=live[1],clock=started;
  await $('source-0').onclick();
  check(live[0].synth&&live[1]===piano&&clock===started&&loop[0]===.5,'切换打断伴奏');
  check(live[0].sources.size>=2,'未安排跨循环的延音');
  await $('source-0').onclick();
  check(!live[0].synth&&live[1]===piano,'未切回录音');
  T[9].el('.mix').click();T[10].el('.mix').click();
  check(!selected.has(0)&&selected.has(9)&&selected.has(10),'子轨组合');
  await $('source-9').onclick();
  check(live.some(t=>t.i===9&&t.synth)&&$('detail').textContent.includes('tone.flac'),'子轨合成和音符出处');
  T[0].el('.mix').click();
  check(selected.has(0)&&!selected.has(9)&&!selected.has(10),'父轨互斥');
  T[3].el('.mix').click();T[6].el('.mix').click();
  check(!selected.has(3)&&selected.has(6),'鼓组互斥');
  pause();
  check(!live.length&&!playing&&!loading,'暂停');
  await ctx.close();
  ctx=new OfflineAudioContext(1,44100,44100);bus=ctx.createGain();bus.connect(ctx.destination);
  loop=null;
  await switchSource(0);await switchSource(6);
  playTrack(0,null,0,.4);playTrack(6,null,0,.4);
  const wave=(await ctx.startRendering()).getChannelData(0);
  const crossings=wave.slice(0,4410).filter((x,i)=>i>0&&x>0&&wave[i-1]<=0).length;
  check(crossings>=45&&crossings<=47,'延音中途进入时弯音不正确');
  check(wave.slice(8820,13230).some(v=>Math.abs(v)>.15),'底鼓缺失');
  check(wave.slice(26460).every(v=>v===0),'音符结束后仍有声音');
""")

    def test_study_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracks = [dict(id='piano', label='钢琴', family='键盘', file='piano.flac'),
                      dict(id='lead', label='导唱', family='人声', file='lead.flac')]
            for i, t in enumerate(tracks, 1):
                sf.write(root / t['file'], .1 * np.sin(.05 * i * np.arange(44100)), 44100)
            (root / 'study.json').write_text(json.dumps(dict(title='听辨', tracks=tracks)))
            study.build(root, root / 'study')
            self.check_page(root / 'study' / '分轨试听.html', """
  check(!document.querySelector('.source'),'手工页出现自动转谱开关');
  $('loop').click();
  await loadSources([new File([bytes(encoded[1])],'06 人声.flac')]);
  check(!loop&&T.length===3&&!$('ab').hidden,'载入录音后未重置旧循环');
  $('offset').value=150;$('offset').onchange({target:$('offset')});
  $('sets').lastElementChild.click();
  seek(.1);$('loop').click();
  await start(.25);
  check(playing&&selected.has(0)&&selected.has(2),$('hint').textContent||'录音人声与重建');
  $('ab').click();
  check(selected.has(0)&&selected.has(1)&&!selected.has(2),'未切回导唱');
  const saved=position;
  $('ab').click();
  check(selected.has(0)&&selected.has(2)&&!selected.has(1),'未切回录音');
  check(loop[0]===.1&&offset===.15&&position===saved,'切换后循环、偏移或播放位置改变');
  pause();
""")
