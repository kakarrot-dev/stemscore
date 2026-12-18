"""将本地音轨目录中的听辨标注、FLAC 和 MIDI 打包为可对照的单文件页面。"""
from pathlib import Path
import argparse
import base64
import json
import math
import re
import numpy as np
import soundfile as sf
from split import ROOT, make_page as package_audio, peaks, SR


def make_page(target, name, obj, audio_dir=None, *, bank=None):
    template = (ROOT/'study_player.html').read_text()
    for script in ('player_audio', 'player_editor', 'player_sampler'):
        template = template.replace('__' + script.upper() + '__', (ROOT/(script + '.js')).read_text())
    samples = json.dumps(bank or {}, separators=(',', ':')).replace('<', r'\u003c')
    template = template.replace('__SAMPLES__', samples)
    package_audio(target, name, obj, audio_dir, template=template)


def build(folder, output):
    source = folder.resolve()
    data = json.loads((source / 'study.json').read_text(encoding='utf-8'))
    title = data.pop('title')
    if not isinstance(title, str) or not title.strip():
        raise ValueError('缺少曲名')
    tracks, cues = data['tracks'], data.get('cues', [])
    if not tracks or not any(t['family'] != '人声' for t in tracks):
        raise ValueError('需要至少一个器乐声部')
    if any(not isinstance(name, str) or not math.isfinite(start) or start < 0 for start, name in cues):
        raise ValueError('段落标注无效')
    files, ids = set(), set()
    frames = None
    for track in tracks:
        name = track['file']
        path = source / name
        if (path.name != name or path.suffix.lower() != '.flac' or path.is_symlink()
                or name in files or track['id'] in ids):
            raise ValueError('每个声部必须对应目录中的独立 FLAC 文件')
        files.add(name)
        ids.add(track['id'])
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        if frames is None:
            frames = len(audio)
        if (not frames or rate != SR or len(audio) != frames or audio.shape[1] > 2
                or not np.isfinite(audio).all()):
            raise ValueError('所有 FLAC 必须为同长度的单声道或双声道 44.1 kHz 音频')
        initial = track.get('at')
        track.update(peaks(audio.T))
        if initial is not None and 0 <= initial < frames / SR:
            track['at'] = initial
        notes = track.get('notes', [])
        if any(not (0 <= t < t + d <= frames / SR + .001 and 0 <= p < 128 and 0 < v < 128)
               for t, d, p, v in notes):
            raise ValueError('音符超出时间或音高范围')
        track['mid'] = int(np.median([n[2] for n in notes])) if notes else 60
        if not re.fullmatch('#[0-9a-fA-F]{6}', track.get('color', '')):
            track['color'] = '#b8cbde'
        if not (-1 <= track.get('pan', 0) <= 1 and 0 <= track.get('mix', 1) <= 1):
            raise ValueError('声像或电平超出范围')
        track.pop('local', None)
    data.update(demo=True, duration=frames/SR)
    midi = source / 'study.mid'
    if midi.exists():
        if midi.is_symlink() or midi.read_bytes()[:4] != b'MThd':
            raise ValueError('MIDI 文件无效')
        data['midi'] = base64.b64encode(midi.read_bytes()).decode('ascii')
    output.mkdir(parents=True, exist_ok=True)
    if (output / '分轨试听.html').exists():
        raise FileExistsError('目标页面已存在，请指定另一目录')
    make_page(output, title, data, audio_dir=source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.folder, args.output)
