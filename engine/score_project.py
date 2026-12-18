"""旧版谱面工程的开发回归入口，不随分轨应用打包。"""
import base64
import json
import shutil
import tempfile

import numpy as np
import soundfile as sf
import torch

from split import ROOT, SR, labels, peaks, prepare_sources, progress
from study import make_page
from analysis_audio import analyze, enrich_structure
from transcribe import PROGRAM, transcribe_with_bends, transcribe_drums, write_midi, bar_alignment
from performance import bass_program, controllers, review_points
from score_models import beat_grid, refine
from instruments import INSTRUMENTS, resolve_families, separate_instruments, suppress_bleed
from track_plan import plan_tracks
from models import SOUNDFONT, SAMPLE_LICENSE, SAMPLE_CREDITS, SAMPLE_FILES, soundfont_ready


def score(parts, extra, analysis, model_dir, *, estimates=None):
    # 先对照原轨和细分轨。子轨没有有效音符时回退，不重复导出父子音符。
    melody = {k: parts[k] for k in PROGRAM if analysis['signals'][k]['active']}
    children = {p: [k for k in extra if INSTRUMENTS[k][1] == p] for p in (*PROGRAM, 'other')}
    if len(children['other']) > 1 and analysis['signals']['other']['active']:
        melody['other'] = parts['other']
    melody.update(extra)
    notes, bends = transcribe_with_bends(melody, SR)
    counts = {k: len(events) for k, events in notes.items()}
    identities = {}
    if (model_dir / 'muscriptor-medium/model.safetensors').is_file() and any(notes.values()):
        progress(82, '用 MuScriptor 复核各独立录音')
        notes, bends = refine(melody, notes, bends, SR, model_dir, identities=identities)
        for key, identity in identities.items():
            counts[key] += identity.get('recovered', 0)
        analysis['models'].append('MuScriptor Medium')
    elif any(notes.values()):
        analysis['warnings'].append('本次未使用 MuScriptor 复核，旋律由 Basic Pitch 估算。')
    assigned, review = resolve_families(notes, melody, children, SR)
    notes = suppress_bleed(assigned, melody, SR)
    residual = [k for k, keys in children.items() if notes.get(k) and any(notes.get(c) for c in keys)]
    for key in residual:
        review[key] = '合轨 MIDI 仅补充细分轨未覆盖的音符'
    for key, events in assigned.items():
        if len(events) > len(notes.get(key, ())):
            review.setdefault(key, '已剔除疑似串音，建议对照录音')
    analysis['residual'] = residual
    analysis['attribution'] = {
        k: dict(candidates=count, kept=len(notes.get(k, ())), review=review.get(k, ''))
        for k, count in counts.items()
    }
    if analysis['signals']['drums']['active']:
        notes.update(transcribe_drums(parts, SR, estimates=estimates))
    notes = {k: v for k, v in notes.items() if v}
    # 录音由定轨阶段决定，弱奏、气声等即使没检出可靠音符也能独听。
    parts.update(extra)
    notes = {k: notes[k] for k in [*labels, *extra] if k in notes}
    programs = {k: INSTRUMENTS[k][2] for k in extra if k in notes}
    programs.update({t['id']: t['program'] for t in analysis.get('trackPlan', [])
                     if t['id'] in notes and 'program' in t})
    if 'double-bass' in programs:
        programs['double-bass'] = bass_program(parts['double-bass'], notes['double-bass'], SR)
    if 'bass' in notes and 'bass' not in residual and bass_program(parts['bass'], notes['bass'], SR) == 32:
        programs['bass'] = 32
    if 'other' in notes:
        programs['other'] = 0
    programs.update({k: v['program'] for k, v in identities.items() if k in notes})
    analysis['identities'] = {k: v for k, v in identities.items() if k in notes}
    analysis['merged'] = [k for k in children if k in notes and k not in identities]
    curves = {}
    for k in notes.keys() & bends.keys():
        kept = {(event[0], event[2]) for event in notes[k]}
        curves[k] = [curve for curve in bends[k] if (curve[0], curve[1]) in kept]
    return notes, curves, programs


def analyze_instruments(target, x, parts, backing, route):
    from drums import split_drums
    model_dir = ROOT / 'model'
    progress(30, '分别分析伴奏与人声')
    extra, estimates, refinements = {}, {}, {}
    warnings = []
    models = ['Demucs', 'Basic Pitch']
    if (model_dir / 'mega.ckpt').exists() or (model_dir / 'mega.yaml').exists():
        # 候选轨使用独立的临时目录。macOS 删除映射文件后，已选中的映射
        # 仍可用到转谱、写出完成，落选的候选随即释放。
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            extra, estimates = separate_instruments(torch.from_numpy(backing), parts, model_dir, scratch,
                                                     progress, refinements=refinements)
        models.append('Mega 53 v1')
    else:
        warnings.append('未安装 Mega 53，本次使用六个基础声部及鼓组估算。')
    progress(70, '按音色和乐句确认独立演奏')
    analysis = analyze(parts, SR)
    analysis['separation'] = dict(route=route, instruments='accompaniment', vocals='vocals',
                                  beatReference='mix', continuousSources=refinements)
    extra, plan, evidence = plan_tracks(parts, extra, analysis['signals'], labels, SR)
    analysis['trackPlan'] = plan
    analysis['timbreEvidence'] = evidence
    progress(72, '估计拍点、速度、调性与和弦')
    grid = beat_grid(x.numpy(), SR, model_dir)
    analysis['tempoSource'] = 'onsets' if analysis['bpm'] else None
    if grid:
        analysis.update(grid)
        models.append('Beat This!')
        if grid['tempoMap']:
            # 页面给出主速度，MIDI 按分段速度换算。起音检测的置信度不适用于模型拍点。
            times, speeds = np.asarray(grid['tempoMap']).T
            longest = np.diff(times, append=x.shape[1] / SR).argmax()
            analysis.update(bpm=round(float(speeds[longest]), 1),
                            tempoSource='Beat This!', tempoConfidence=None)
    else:
        warnings.append('未安装 Beat This!，使用全曲估算速度。')
    analysis.update(models=models, warnings=warnings, midiBpm=analysis['bpm'] or 120)
    enrich_structure(analysis, parts, SR)
    progress(74, '细分鼓组与打击乐')
    parts.update(split_drums(parts['drums'], SR, estimates=estimates))
    progress(76, '逐轨识别音高、弯音和打击乐起音')
    notes, bends, programs = score(parts, extra, analysis, model_dir, estimates=estimates)
    return analysis, notes, bends, programs


def write(target, x, parts, name):
    backing, route = prepare_sources(x, parts)
    result = analyze_instruments(target, x, parts, backing, route)
    export(target, x, parts, name, *result, backing=backing)


def export(target, x, parts, name, analysis, notes, bends, programs, *, backing):
    warnings = analysis['warnings']
    progress(85, '核对演奏力度、声像与小节位置')
    controls = controllers(parts, notes, SR, analysis.get('residual', []))
    analysis['review'] = review_points(parts, notes, SR, analysis)
    layout = {}
    mid = target / '估算音符.mid'
    settings = dict(programs=programs, bends=bends, tempo_map=analysis.get('tempoMap'),
                    meter=analysis['meter'], cues=analysis['cues'], controls=controls)
    exported = write_midi(mid, notes, analysis['midiBpm'], layout=layout, **settings)
    aligned = {}
    if notes and analysis['meter'] and analysis['firstDownbeat'] is not None:
        grid_tempo = analysis['gridTempoMap'] or settings['tempo_map']
        ticks, seconds = bar_alignment(analysis['midiBpm'], grid_tempo,
                                       analysis['meter'], analysis['firstDownbeat'])
        analysis['audioOffset'] = seconds
        if ticks or grid_tempo != settings['tempo_map']:
            grid_file = target / '小节对齐.mid'
            write_midi(grid_file, notes, analysis['midiBpm'], shift=ticks,
                       **{**settings, 'tempo_map': grid_tempo})
            aligned = dict(gridMidi=base64.b64encode(grid_file.read_bytes()).decode('ascii'),
                           shiftTicks=ticks)
    if not notes:
        warnings.append('没有检出足够可靠的音符，MIDI 只保留速度信息。')
    if sum(map(len, exported.values())) < sum(map(len, bends.values())):
        warnings.append('部分复音缺少独立弯音通道，未导出的音高曲线保留在解析文件中。')

    plan = {t['id']: t for t in analysis['trackPlan']}
    names = {**labels, **{k: INSTRUMENTS[k][0] for k in plan if k in INSTRUMENTS}}
    if shutil.disk_usage(target).free < x.shape[1] * (len(names) + 1) * 15:
        raise ValueError('磁盘空间不足以保存全部分轨和试听页。')
    progress(86, '保存用于配器分析的伴奏')
    max_level = max(float(x.abs().max()), float(backing.max()), -float(backing.min()))
    for k in names:
        a = parts[k]
        if a.shape != x.shape or not np.isfinite(a).all():
            raise RuntimeError('音轨长度或数据异常。')
        max_level = max(max_level, float(a.max()), -float(a.min()))
    gain = min(1., .985 / max(max_level, 1e-7))
    backing = backing * gain
    analysis['backingFile'] = '伴奏.flac'
    sf.write(target / analysis['backingFile'], backing.T, SR, subtype='PCM_24')
    accompaniment = dict(id='accompaniment', label='伴奏', file=analysis['backingFile'],
                         notes=[], mid=60, **peaks(backing))
    del backing
    tracks = []
    pairs = {}
    for i, (k, label) in enumerate(names.items()):
        y = parts[k] * gain
        progress(86 + 11 * i / len(names), '保存 ' + label)
        file = f'{i+1:02d} {label}.flac'
        path = target / file
        sf.write(path, y.T, SR, subtype='PCM_24')
        info = sf.info(path)
        if info.frames != x.shape[-1] or info.channels != 2 or info.samplerate != SR:
            raise RuntimeError('导出音频未正确对齐。')
        events = notes.get(k, [])
        middle = int(np.median([n[2] for n in events])) if events else 60
        title = analysis['identities'].get(k, {}).get('name', plan[k]['label'])
        plan[k].update(label=title, file=file, noteCount=len(events))
        track = dict(id=k, label=title, file=file, notes=events, mid=middle, **peaks(y))
        if k in INSTRUMENTS:
            track.update(parent=INSTRUMENTS[k][1],
                         detail=f'从原录音估算的{title}，可能含串音。与对应基础轨互斥。')
        if events:
            pairs[k] = file
            track['bends'] = exported.get(k, [])
            track['layout'] = layout[k]
            track['controls'] = controls.get(k, [])
            if k in programs or k in PROGRAM:
                track['program'] = programs.get(k, PROGRAM.get(k))
        tracks.append(track)
    bank, license_text = None, ''
    if notes:
        model_dir = ROOT / 'model'
        if any((model_dir / name).exists() for name in SAMPLE_FILES):
            if not soundfont_ready(model_dir):
                raise RuntimeError('采样音源或许可校验失败，请重新运行 engine/models.py。')
            from samples import build_bank
            progress(97, '提取本曲使用的乐器采样')
            bank = build_bank(model_dir / SOUNDFONT, tracks)
            license_text = '\n\n'.join((model_dir / name).read_text()
                                        for name in (SAMPLE_LICENSE, SAMPLE_CREDITS))
            analysis['sampleBank'] = 'MuseScore General HQ 0.2.1'
        else:
            warnings.append('未安装采样库，重建仅提供基础合成音。')
    report = dict(analysis=analysis, notes=notes, duration=x.shape[-1]/SR, gain=gain, sampleRate=SR,
                  midiSources=pairs, bends=bends, midiBends=exported, controllers=controls,
                  programs={t['id']: t['program'] for t in tracks if 'program' in t})
    (target / '解析.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    progress(98, '生成本地试听页面')
    obj = dict(tracks=tracks, backing=accompaniment, license=license_text,
               duration=x.shape[-1]/SR, gain=gain, analysis=analysis,
               cues=analysis['cues'], midi=base64.b64encode(mid.read_bytes()).decode('ascii'),
               **aligned)
    make_page(target, name, obj, bank=bank)
