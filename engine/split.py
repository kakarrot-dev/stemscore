"""分离人声和伴奏，按音色拆分配器，打包本地组合试听页。"""
from pathlib import Path
from fractions import Fraction
import os, sys, shutil, subprocess, hashlib, tempfile, base64, json, html
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'packages')]
os.environ['TORCH_HOME']=str(ROOT/'model')
os.environ['XDG_CACHE_HOME']=str(ROOT/'cache')
import numpy as np
import soundfile as sf
import torch
from demucs.htdemucs import HTDemucs
from demucs.apply import apply_model
from demucs.states import load_model
import julius
from analysis_audio import signal_levels
from accompaniment import clean_accompaniment, partition_stem, split_vocals, stem_corrections
from drums import KIT_LABELS, split_kit
from instruments import DRUM_HEADS, INSTRUMENTS, extract_candidates, refine_groups, select, take_drum_guides
from listening import load_listening
from track_plan import plan_tracks
from models import DEMUCS, DEMUCS_SHA

SR=44100
model_file=ROOT/'model'/DEMUCS
digest=DEMUCS_SHA
labels={'guitar':'吉他','piano':'钢琴','bass':'贝斯','drums':'完整鼓组','other':'其他伴奏','vocals':'人声','kick':'底鼓','snare':'军鼓','hats':'镲片与高频打击'}
BASE = {key: labels[key] for key in list(labels)[:6]}
RESIDUALS = {'guitar-remainder': ('guitar', '其余吉他'),
             'piano-remainder': ('piano', '其余键盘'),
             'vocal-remainder': ('vocals', '其余人声'),
             'percussion': ('drums', KIT_LABELS['percussion']),
             'remainder': ('other', '未归类声音'),
             'faint': ('unassigned', '微弱声部')}


def track_family(key):
    if key in KIT_LABELS:
        return 'drums'
    if key in RESIDUALS:
        return RESIDUALS[key][0]
    return INSTRUMENTS[key][1] if key in INSTRUMENTS else key


def progress(percent,message):
    print(f'{int(percent)}|{message}',flush=True)

def read(path,temporary):
    if not path.is_file() or not os.access(path,os.R_OK):
        raise ValueError('无法读取音频，请确认本地文件可用。')
    try:
        f=sf.SoundFile(path)
    except sf.LibsndfileError:
        temp=temporary/'input.wav'
        r=subprocess.run(['/usr/bin/afconvert',str(path),str(temp),'-f','WAVE','-d','LEF32@44100','-c','2'],capture_output=True)
        if r.returncode:
            raise ValueError('无法解码文件。请选择可正常读取、无加密的 WAV、FLAC、MP3 或 M4A。')
        f=sf.SoundFile(temp)
    with f:
        if f.channels not in (1,2):raise ValueError('请选择单声道或双声道音频。')
        rate=f.samplerate
        if not 8000<=rate<=192000 or len(f)<.25*rate:raise ValueError('音频太短或采样率无效。')
        if len(f)>rate*1200:raise ValueError('本机内存有限，请先将音频分成每段不超过 20 分钟的文件。')
        data=f.read(dtype='float32',always_2d=True).T.copy()
    if not np.isfinite(data).all() or np.std(data)<1e-7:raise ValueError('没有可用的音频信号。')
    x=torch.from_numpy(data)
    if x.shape[0]==1:x=x.expand(2,-1).contiguous()
    if rate!=SR:x=julius.resample_frac(x,rate,SR)
    return x.contiguous()

def load():
    with model_file.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('分离模型校验失败。')
    with torch.serialization.safe_globals([HTDemucs,Fraction]):
        package=torch.load(model_file,map_location='cpu',weights_only=True)
    m=load_model(package).eval()
    if m.samplerate!=SR or set(m.sources)!=set(list(labels)[:6]):raise RuntimeError('分离模型与输出格式不匹配。')
    return m

@torch.inference_mode()
def separate(x, *, backing=False):
    initial, title = (17, '从伴奏分离乐器组') if backing else (3, '分离人声与伴奏')
    progress(initial,title)
    m=load()
    ref=x.mean(0)
    scale=max(float(ref.std()),.05*float(x.std()),1e-7)
    mean=float(ref.mean())
    n=x.shape[1]
    block=int(m.segment*SR)
    step=block//2
    y=torch.zeros((len(m.sources),2,n))
    total=torch.zeros(n)
    weight=torch.minimum(torch.arange(1,block+1),torch.arange(block,0,-1)).float()
    weight/=block/2
    for i,start in enumerate(range(0,n,step)):
        chunk=(x[:,start:start+block]-mean)/scale
        length=chunk.shape[1]
        result=apply_model(m,chunk[None],shifts=0,split=False,device='cpu')[0]
        w=weight[:length]
        y[:,:,start:start+length]+=result*w
        total[start:start+length]+=w
        progress(initial+12*min(1,(start+step)/n),f'{title}　{min(n,start+step)/SR:.0f} / {n/SR:.0f} 秒')
    y/=total
    y*=scale
    if not torch.isfinite(y).all():raise ValueError('模型输出出现无效采样，未保存文件。')
    by_name=dict(zip(m.sources,y.numpy()))
    # 模型误差留在「其他伴奏」。各轨使用同一增益，前六轨相加回到输入混音。
    by_name['other']+=x.numpy()-y.sum(0).numpy()
    return by_name


def prepare_sources(x, parts):
    """先固定人声和伴奏。第一次分离的乐器仅用于保护伴奏中的瞬态。"""
    signals = signal_levels(parts, SR)
    if not signals['vocals']['active']:
        # 没有足够的人声证据时，原输入就是伴奏，避免把器乐当歌声二次滤除。
        parts['other'] = parts['other'] + parts['vocals']
        parts['vocals'] = np.zeros_like(parts['vocals'])
        return x.numpy(), 'instrumental'
    if not any(v['active'] for k, v in signals.items() if k != 'vocals'):
        for key in parts:
            parts[key] = x.numpy() if key == 'vocals' else np.zeros_like(parts[key])
        return parts['other'], 'voice'

    progress(16, '抑制伴奏中的残留人声')
    backing = clean_accompaniment(parts, SR)
    if backing.shape != tuple(x.shape) or not np.isfinite(backing).all():
        raise RuntimeError('伴奏长度或数据异常。')
    vocals = x.numpy() - backing
    # 第二次仅拆伴奏，暂时保留所有分离余量。等乐器定轨后再用独立人声参照核对。
    parts.update(separate(torch.from_numpy(backing), backing=True))
    parts['other'] += parts['vocals']
    parts['vocals'] = vocals
    return backing, 'vocal-and-instrumental'

def peaks(y):
    # 音量概览为分轨音频实测，推荐从连续两秒内较响的位置开始播放。
    size=max(1,int(np.ceil(y.shape[-1]/2300)))
    z=np.max(np.abs(y),axis=0)
    z=np.maximum.reduceat(z,np.arange(0,len(z),size))
    win=min(len(z),max(1,round(SR*2/size)))
    score=np.convolve(z*z,np.ones(win)/win,'valid')
    start=max(0,float(score.argmax()*size/SR-.12))
    maximum=float(z.max())
    waveform=(np.sqrt(z/max(1e-8,maximum))*255).round().astype('uint8')
    return dict(peak=maximum,at=round(start,3),wave=base64.b64encode(waveform.tobytes()).decode('ascii'))


def activity(y, sections):
    """按实际导出增益计算双声道 RMS。段落按原始采样边界汇总，不跨段平均分贝。"""
    frames = y.shape[1]
    step = SR // 4
    end = frames // step * step
    windows = y[:, :end].reshape(2, -1, step)
    power = np.einsum('ijk,ijk->j', windows, windows, dtype=np.float64) / (2 * step)

    def mean_power(a, b):
        clip = y[:, a:b]
        if not clip.size:
            return 0.
        return np.einsum('ij,ij->', clip, clip, dtype=np.float64) / clip.size

    def db(values):
        return np.round(10 * np.log10(np.maximum(values, 1e-12)), 1).tolist()

    if end < frames:
        power = np.append(power, mean_power(end, frames))
    result = dict(step=step / SR, db=db(power))
    if sections:
        edges = [round(s['start'] * SR) for s in sections] + [frames]
        result['sections'] = db([mean_power(a, b) for a, b in zip(edges, edges[1:])])
    return result


def mix_tracks(parts, candidates, backing):
    """每个声部只出现一次。未能归类的声音也保留在伴奏中。"""
    signals = signal_levels(parts, SR)
    extra, plan, _ = plan_tracks(parts, candidates, signals, BASE, SR)
    tracks = {}
    if np.any(parts['vocals']):
        tracks['vocals'] = ('人声', parts['vocals'])
    if not np.any(backing):
        return tracks

    # 未达活动门限的基础轨一起试听，不把它们的声音计入 05 或送去消唱。
    faint = []
    for family in ('guitar', 'piano', 'bass', 'drums', 'other'):
        group = [t for t in plan if t['family'] == family and t['role'] == 'part']
        parent = parts[family]
        if not group:
            if family == 'other':
                if np.any(parent):
                    tracks['remainder'] = (RESIDUALS['remainder'][1], parent)
            elif np.any(parent):
                faint.append(parent)
            continue
        if group[0]['id'] == family:
            tracks[family] = (group[0]['label'], parent)
            continue
        estimates = {t['id']: extra[t['id']] for t in group}
        children, rest = partition_stem(parent, estimates, SR, sustain=family in ('guitar', 'piano'))
        for t in group:
            key = t['id']
            if np.any(children[key]):
                tracks[key] = (t['label'], children[key])
        if max(rest.max(), -rest.min()) > 1e-6:
            key = 'remainder' if family == 'other' else family + '-remainder'
            tracks[key] = (RESIDUALS[key][1], rest)
    if faint:
        tracks['faint'] = (RESIDUALS['faint'][1], sum(faint[1:], faint[0]))
    return tracks


def finish_mix(parts, tracks, backing, guide):
    """把校正同时写回可见分轨、基础轨和伴奏，原曲回混保持不变。"""
    audio = {k: y for k, (_, y) in tracks.items() if k != 'vocals'}
    families = {k: track_family(k) for k in audio}
    melodic = [k for k in audio if families[k] in ('guitar', 'piano')]
    changes = stem_corrections(audio, parts['vocals'], guide, melodic, SR)
    if not changes:
        return
    total = np.zeros_like(backing) if guide is not None else None
    for key, delta in changes.items():
        audio[key] += delta
        # 沿用整组录音的轨道与基础轨共享同一数组，只加一次。
        parent = parts[families[key]]
        if audio[key] is not parent:
            parent += delta
        if total is not None:
            total += delta
    if total is not None:
        backing += total
        parts['vocals'] -= total


def write(target, x, parts, name, *, listening=None):
    backing, route = prepare_sources(x, parts)
    candidates = {}
    drum_guides = {}
    guide = None
    model_dir = ROOT / 'model'
    mega = any((model_dir / f).exists() for f in ('mega.ckpt', 'mega.yaml'))
    if np.any(backing) and mega:
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            if route == 'vocal-and-instrumental':
                guide = extract_candidates(x, model_dir, scratch,
                                           lambda f, msg: progress(30 + 14*f, msg), reference=True).get('vocal')
            start = 44 if route == 'vocal-and-instrumental' else 30
            # 宽泛的打击乐估计会重复覆盖具体鼓件，直接从鼓组余量取得该轨。
            active = signal_levels(parts, SR)['drums']['active']
            drum_heads = DRUM_HEADS.keys() - {'percussion'} if active else False
            raw = extract_candidates(torch.from_numpy(backing), model_dir, scratch,
                                     lambda f, msg: progress(start + (65-start)*f, msg),
                                     drum_heads=drum_heads)
            drum_guides = take_drum_guides(raw)
            progress(65, '按音色区分配器')
            refine_groups(raw, parts)
            candidates = select(raw, parts, inplace=True)
            del raw
    tracks = mix_tracks(parts, candidates, backing)
    del candidates
    progress(67, '核对乐器尾音和残留人声')
    finish_mix(parts, tracks, backing, guide)
    del guide
    # 先归还串音再细分，主唱和和声只使用最终的 06 人声。
    if 'vocals' in tracks and mega:
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            progress(68, '区分主唱与和声')
            singers = extract_candidates(torch.from_numpy(parts['vocals']), model_dir, scratch,
                                         lambda f, msg: progress(68 + 14*f, msg), vocals=True)
            music = {k: parts[k] for k in BASE if k != 'vocals'} if route != 'voice' else None
            voices = split_vocals(parts['vocals'], singers, SR, instruments=music)
            if voices:
                del tracks['vocals']
                expanded = {}
                for key, audio in voices.items():
                    label = RESIDUALS[key][1] if key in RESIDUALS else INSTRUMENTS[key][0]
                    expanded[key] = (label, audio)
                tracks = expanded | tracks
            del singers
    # 在人声校正阶段保留完整鼓组。试听页只用细分录音，04 仍供整组导入。
    if 'drums' in tracks and drum_guides:
        progress(83, '从鼓组细分鼓件和其他打击乐')
        kit = split_kit(parts['drums'], SR, estimates=drum_guides)
        if kit:
            expanded = {}
            for key, item in tracks.items():
                if key == 'drums':
                    expanded.update({k: (KIT_LABELS[k], audio) for k, audio in kit.items()})
                else:
                    expanded[key] = item
            tracks = expanded
    del drum_guides
    export_mix(target, x, parts, name, tracks, backing, listening=listening)


def export_mix(target, x, parts, name, tracks, backing, *, listening=None):
    # 01–06 仍可导入已有听辨工程。页面只嵌入可直接相加的分轨和伴奏。
    files = {k: (label, parts[k]) for k, label in BASE.items()}
    for key, item in tracks.items():
        if key not in BASE:
            files[key] = item
    if np.any(backing):
        files['accompaniment'] = ('伴奏', backing)
    if shutil.disk_usage(target).free < x.shape[1] * len(files) * 15:
        raise ValueError('磁盘空间不足以保存分轨和试听页。')
    maximum = float(x.abs().max())
    for _, audio in files.values():
        if audio.shape != tuple(x.shape) or not np.isfinite(audio).all():
            raise RuntimeError('音轨长度或数据异常。')
        maximum = max(maximum, float(audio.max()), -float(audio.min()))
    gain = min(1., .985 / max(maximum, 1e-7))
    meta = {}
    for i, (key, (label, audio)) in enumerate(files.items(), 1):
        progress(85 + 12*(i-1)/len(files), '保存 ' + label)
        filename = '伴奏.flac' if key == 'accompaniment' else f'{i:02d} {label}.flac'
        y = audio * gain
        sf.write(target / filename, y.T, SR, subtype='PCM_24')
        info = sf.info(target / filename)
        if (info.frames, info.channels, info.samplerate) != (x.shape[-1], 2, SR):
            raise RuntimeError('导出音频未正确对齐。')
        if key in tracks or key == 'accompaniment':
            title = tracks[key][0] if key in tracks else label
            meta[key] = dict(id=key, label=title, file=filename, **peaks(y))
            if key in tracks:
                meta[key].update(family=track_family(key), role='residual' if key in RESIDUALS else 'part')
                meta[key]['activity'] = activity(y, listening['sections'] if listening else None)
    progress(98, '生成组合试听页')
    data = dict(duration=x.shape[-1]/SR, gain=gain,
                tracks=[meta[k] for k in tracks], backing=meta.get('accompaniment'))
    if listening is not None:
        data['listening'] = listening
    make_page(target, name, data)


def make_page(target,name,obj,audio_dir=None,*,template=None):
    audio_dir=audio_dir or target
    tracks=obj['tracks'] + ([obj['backing']] if obj.get('backing') else [])
    if template is None:
        template = (ROOT/'player.html').read_text()
    head,tail=template.split('__SOUNDS__')
    with (target/'分轨试听.html').open('w',encoding='utf-8') as f:
        meta=json.dumps(obj,ensure_ascii=False).replace('<',r'\u003c')
        before,after=head.split('__META__')
        f.write(before.replace('__PROJECT__',html.escape(name))+meta)
        f.write(after)
        f.write('[')
        for i,t in enumerate(tracks):
            if i:f.write(',')
            f.write('"')
            with (audio_dir/t['file']).open('rb') as src:
                while data:=src.read(3*131072):f.write(base64.b64encode(data).decode('ascii'))
            f.write('"')
        f.write(']')
        f.write(tail)

def main(src,parent,*,writer=None,listening_path=None):
    torch.set_num_threads(min(6,os.cpu_count() or 4))
    progress(1,'在本机读取音频')
    if not parent.is_dir():raise ValueError('输出文件夹不存在。')
    name=' '.join(src.stem.split())[:50].lstrip('.') or '音频'
    with tempfile.TemporaryDirectory(dir=parent,prefix='.processing-') as tmp:
        root=Path(tmp)
        x=read(src,root)
        # 听辨只描述编曲和推荐试听的录音，不凭文字增加、删除或复制声部。
        listening=None
        if writer is None:
            sidecar=src.with_name(src.name+'.听辨.json')
            if listening_path is not None or sidecar.exists():
                progress(2,'核对听辨标注与原曲版本')
                listening=load_listening(src,listening_path or sidecar,x.shape[1]/SR)
        if shutil.disk_usage(parent).free<max(300<<20,x.shape[-1]*125):
            raise ValueError('磁盘剩余空间不足，请清理空间后重试。')
        result=root/'result'
        result.mkdir()
        parts=separate(x)
        if writer is None:
            write(result,x,parts,name,listening=listening)
        else:
            writer(result,x,parts,name)
        stem=f'{name} · 器乐分轨'
        dest=parent/stem
        i=2
        while dest.exists():
            dest=parent/(stem+' '+str(i))
            i+=1
        result.rename(dest)
    progress(100,str((dest/'分轨试听.html').resolve()))

if __name__=='__main__':
    import argparse, signal
    def cancel(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,cancel)
    try:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('audio',type=Path,metavar='音频文件')
        parser.add_argument('output',type=Path,metavar='已有输出目录')
        parser.add_argument('--listening',type=Path,metavar='听辨.json',help='为原曲加载已完成的听辨标注')
        args=parser.parse_args()
        main(args.audio.resolve(),args.output.resolve(),listening_path=args.listening)
    except KeyboardInterrupt:
        progress(-2,'分轨已取消。')
        sys.exit(130)
    except Exception as e:
        progress(-1,(str(e) or type(e).__name__).replace('\n',' ')[:250])
        sys.exit(1)
