"""将本机授权音频分离为六个模型声部和三个鼓组子轨。"""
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
from analysis_audio import analyze
from transcribe import transcribe, transcribe_drums, write_midi
from models import DEMUCS, DEMUCS_SHA

SR=44100
model_file=ROOT/'model'/DEMUCS
digest=DEMUCS_SHA
labels={'guitar':'吉他','piano':'钢琴','bass':'贝斯','drums':'完整鼓组','other':'其他伴奏','vocals':'人声','kick':'底鼓','snare':'军鼓','hats':'镲片与高频打击'}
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
def separate(x):
    progress(4,'加载本机六轨模型')
    m=load()
    ref=x.mean(0)
    scale=max(float(ref.std()),.05*float(x.std()),1e-7)
    mean=float(ref.mean())
    n=x.shape[1]
    block=int(m.segment*SR)
    step=block*3//4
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
        progress(5+68*min(1,(start+step)/n),f'正在分离声部　{min(n,start+step)/SR:.0f} / {n/SR:.0f} 秒')
    y/=total
    y*=scale
    if not torch.isfinite(y).all():raise ValueError('模型输出出现无效采样，未保存文件。')
    by_name=dict(zip(m.sources,y.numpy()))
    # 模型误差留在「其他伴奏」。各轨使用同一增益，前六轨相加回到输入混音。
    by_name['other']+=x.numpy()-y.sum(0).numpy()
    return by_name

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

def write(target,x,parts,name):
    from drums import split_drums
    progress(74,'估计速度、调性与和弦')
    analysis=analyze(parts,SR)
    progress(75,'细分鼓组与打击乐')
    parts.update(split_drums(parts['drums'],SR))
    progress(76,'逐轨识别旋律与打击乐起音')
    notes=transcribe(parts,SR)
    notes.update(transcribe_drums(parts,SR))
    for key,events in notes.items():
        signal=analysis['signals'].get(key, analysis['signals']['drums'])
        if not signal['active']:
            events.clear()
    # 未检测到稳定速度时，使用固定时间基准保持导入后的秒数对齐。
    analysis['midiBpm']=analysis['bpm'] or 120
    mid=target/'估算音符.mid'
    write_midi(mid,notes,analysis['midiBpm'])
    report=dict(analysis=analysis, notes=notes, duration=x.shape[-1]/SR)
    (target/'解析.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    for k in labels:
        if parts[k].shape!=x.shape or not np.isfinite(parts[k]).all():raise RuntimeError('音轨长度或数据异常。')
    max_level=max(float(np.max(np.abs(a))) for a in [x.numpy(),*parts.values()])
    gain=min(1.,.985/max(max_level,1e-7))
    tracks=[]
    for i,(k,label) in enumerate(labels.items()):
        y=parts[k]*gain
        progress(80+i*2,'保存 '+label)
        file=f'{i+1:02d} {label}.flac'
        path=target/file
        sf.write(path,y.T,SR,subtype='PCM_24')
        info=sf.info(path)
        if info.frames!=x.shape[-1] or info.channels!=2:raise RuntimeError('导出音频未正确对齐。')
        events=notes.get(k,[])
        middle=int(np.median([n[2] for n in events])) if events else 60
        tracks.append(dict(id=k,label=label,file=file,notes=events,mid=middle,**peaks(y)))
    progress(98,'生成本地试听页面')
    obj={'tracks':tracks,'duration':x.shape[-1]/SR,'gain':gain}
    obj['analysis']=analysis
    obj['midi']=base64.b64encode(mid.read_bytes()).decode('ascii')
    make_page(target,name,obj)

def make_page(target,name,obj,audio_dir=None):
    audio_dir=audio_dir or target
    tracks=obj['tracks']
    template=(ROOT/'player.html').read_text()
    head,tail=template.split('__SOUNDS__')
    with (target/'分轨试听.html').open('w',encoding='utf-8') as f:
        meta=json.dumps(obj,ensure_ascii=False).replace('<',r'\u003c')
        before,after=head.split('__META__')
        f.write(before.replace('__PROJECT__',html.escape(name))+meta+after)
        f.write('[')
        for i,t in enumerate(tracks):
            if i:f.write(',')
            f.write('"')
            with (audio_dir/t['file']).open('rb') as src:
                while data:=src.read(3*131072):f.write(base64.b64encode(data).decode('ascii'))
            f.write('"')
        f.write(']')
        f.write(tail)

def main(src,parent):
    torch.set_num_threads(min(6,os.cpu_count() or 4))
    progress(1,'在本机读取音频')
    if not parent.is_dir():raise ValueError('输出文件夹不存在。')
    name=' '.join(src.stem.split())[:50].lstrip('.') or '音频'
    with tempfile.TemporaryDirectory(dir=parent,prefix='.processing-') as tmp:
        root=Path(tmp)
        x=read(src,root)
        if shutil.disk_usage(parent).free<max(300<<20,x.shape[-1]*125):
            raise ValueError('磁盘剩余空间不足，请清理空间后重试。')
        result=root/'result'
        result.mkdir()
        parts=separate(x)
        write(result,x,parts,name)
        stem=f'{name} · 器乐分轨'
        dest=parent/stem
        i=2
        while dest.exists():
            dest=parent/(stem+' '+str(i))
            i+=1
        result.rename(dest)
    progress(100,str((dest/'分轨试听.html').resolve()))

if __name__=='__main__':
    import signal
    def cancel(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,cancel)
    try:
        if len(sys.argv)!=3:
            raise ValueError('用法：python engine/split.py 音频文件 已有输出目录')
        main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
    except KeyboardInterrupt:
        progress(-2,'分轨已取消。')
        sys.exit(130)
    except Exception as e:
        progress(-1,(str(e) or type(e).__name__).replace('\n',' ')[:250])
        sys.exit(1)
