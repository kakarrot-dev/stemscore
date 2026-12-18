"""固定合成片段的本机评估。根目录执行 PYTHONPATH=engine .venv/bin/python -B tests/benchmark_score.py。

起音容差 50 ms，同乐器、同 MIDI 音高一对一匹配。鼓号须完全相同。
合成音色和力度曲线仅用于回归，不能代表真实歌曲准确率。
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import mido
import numpy as np
import torch

import split
import score_project
from analysis_audio import analyze
from instruments import INSTRUMENTS
from track_plan import plan_tracks
from transcribe import PERCUSSION


SR = split.SR
REF = {
    'piano': [[.25, .58, 60, 120], [.25, .58, 64, 65], [.25, .58, 67, 90],
              [1.25, .32, 62, 80], [1.75, .30, 62, 112], [3.25, .62, 65, 100]],
    'guitar': [[.75, .34, 69, 120], [1.25, .12, 71, 85], [1.5, .25, 72, 95],
               [2.25, .95, 69, 110]],
    'bass': [[.25, .38, 36, 120], [.75, .40, 31, 85], [1.25, .40, 38, 110],
             [1.75, .13, 38, 95], [2.25, .78, 33, 110], [3.25, .72, 29, 105]],
    'vocals': [[.5, .65, 76, 110], [1.5, .48, 74, 95], [3., .88, 72, 120]],
    'kick': [[start, .09, 36, v] for start, v in zip((.25, 1.25, 2.25, 3.25), (120, 90, 100, 112))],
    'snare': [[.75, .09, 38, 115], [1.75, .09, 38, 120], [2.75, .09, 38, 94],
              [3.5, .12, 45, 110], [3.75, .09, 38, 115]],
    'hats': [[.25 + .25*i, .23 if i == 14 else .05, 46 if i == 14 else 42, 120 if i%2 else 90]
             for i in range(16)],
}
BENDS = {'guitar': [[2.25, 69, [[2.25, 0], [2.45, 0], [2.95, 100], [3.2, 100]]]]}


def synthesize():
    # 各轨单独渲染。用固定谐波模拟导唱，不使用人声样本。
    colors = {'piano': (.15, 2.4, -.45, [1, .53, .28, .15, .08]),
              'guitar': (.14, 2., .5, [1, .6, .37, .19, .12, .08]),
              'bass': (.21, 1.5, 0., [1, .44, .19]),
              'vocals': (.12, .3, 0., [1, .3, .55, .22, .09])}
    audio = defaultdict(lambda: np.zeros((2, round(4.5 * SR)), np.float32))
    rng = np.random.default_rng(7301)
    for key, notes in REF.items():
        for start, length, pitch, velocity in notes:
            t = np.arange(round(length * SR)) / SR
            pan = 0.
            if key in colors:
                gain, decay, pan, harmonics = colors[key]
                cents = 0.
                for a, p, points in BENDS.get(key, []):
                    if (start, pitch) == (a, p):
                        cents = np.interp(t + start, *np.transpose(points))
                hz = 440 * 2 ** ((pitch - 69 + cents / 100) / 12)
                phase = np.cumsum(np.broadcast_to(hz, t.shape) * (2*np.pi / SR))
                sound = sum(g * np.sin(i * phase) for i, g in enumerate(harmonics, 1))
                sound *= gain * np.exp(-decay*t) * np.minimum(1, t / .004)
                sound *= np.minimum(1, (length - t) / .015)
            else:
                if pitch == 36:
                    sound = .38 * np.sin(2*np.pi*(58*t + .8*(1-np.exp(-110*t))))
                elif pitch == 38:
                    sound = .17 * np.sin(2*np.pi*178*t) + .085 * rng.normal(size=len(t))
                elif pitch == 45:
                    sound = .25 * np.sin(2*np.pi*135*t)
                else:
                    sound = .045 * sum(np.sin(2*np.pi*f*t) for f in (8237, 9743, 12540, 13928))
                sound *= np.exp(-1.7*t/length)
            dest = audio['toms' if pitch == 45 and key == 'snare' else key]
            i = round(start * SR)
            dest[:, i:i+len(t)] += sound * (velocity / 120)**2 * np.sqrt([[1-pan], [1+pan]])
    guides = {key: audio[key] for key in (*PERCUSSION, 'toms')}
    stems = {key: audio[key] for key in list(split.labels)[:6]}
    stems['drums'] = sum(guides.values())
    mixed = torch.from_numpy(sum(stems.values()))
    stems.update(guides)
    stems['snare'] = guides['snare'] + guides['toms']
    return mixed, stems, guides


def evaluate_tracks():
    """直接提供已知候选，按实际演奏轨和每个候选的去向核对，保留细分音色。"""
    sr = 8000
    t = np.arange(2*sr) / sr

    def tone(hz, overtone=.12):
        phase = 2 * np.pi * hz * t
        return np.tile(.2 * (np.sin(phase) + overtone*np.sin(2*phase)), (2, 1)).astype('f')

    keys = tone(220)
    alternate = (np.arange(len(t)) // (sr//5)) % 2 == 0
    # 每个候选给出独立的预期归属。两条交替遮罩合起来仍是原来的一条演奏。
    cases = [
        ('钢琴、电钢琴同音齐奏', 'piano', {'acoustic-piano': keys, 'digital-piano': tone(220, .85)},
         {'acoustic-piano': 'acoustic-piano', 'digital-piano': 'digital-piano'}),
        ('单键盘交替分配', 'piano', {'acoustic-piano': keys*alternate, 'digital-piano': keys*~alternate},
         {'acoustic-piano': 'piano', 'digital-piano': 'piano'}),
        ('单件低音', 'bass', {'double-bass': tone(82.4)}, {'double-bass': 'bass'}),
        ('主唱和独立和声', 'vocals', {'lead-vocal': tone(330), 'back-vocal': tone(440)*(t >= .6)},
         {'lead-vocal': 'lead-vocal', 'back-vocal': 'back-vocal'}),
    ]
    print('\n定轨决策（已知合成候选，不评估音频分离或转谱）')
    extra = missed = correct = total = 0
    for title, family, candidates, expected in cases:
        signals = {key: {'active': key == family} for key in split.labels}
        parts = {family: sum(candidates.values())}
        _, plan, evidence = plan_tracks(parts, candidates, signals, split.labels, sr)
        visible = [track['id'] for track in plan if track['role'] == 'part']
        target = set(expected.values())
        difference = len(visible) - len(target)
        extra += max(0, difference)
        missed += max(0, -difference)
        hits = sum(dest in visible and evidence[key]['assignedTo'] == dest for key, dest in expected.items())
        correct += hits
        total += len(expected)
        print(f'{title}  演奏轨 {len(visible)}/{len(target)}  归属正确 {hits}/{len(expected)}  {", ".join(visible)}')
    print(f'合计  多拆 {extra}  漏拆 {missed}  候选归属正确 {correct}/{total}')


def read_midi(path):
    """按文件内的速度事件换算秒数。保留轨名，追踪同一轨中独立的弯音通道。"""
    midi = mido.MidiFile(path)
    notes, bends = defaultdict(list), defaultdict(list)
    for track in midi.tracks[1:]:
        seconds, tempo = 0., 500000
        active, wheel = {}, defaultdict(float)
        for msg in mido.merge_tracks([midi.tracks[0], track]):
            seconds += mido.tick2second(msg.time, midi.ticks_per_beat, tempo)
            if msg.type == 'set_tempo':
                tempo = msg.tempo
            elif msg.type == 'pitchwheel':
                wheel[msg.channel] = msg.pitch * 200 / 8192
                for (channel, _), (_, _, points) in active.items():
                    if channel == msg.channel:
                        points.append((seconds, wheel[channel]))
            elif msg.type == 'note_on' and msg.velocity:
                pair = msg.channel, msg.note
                if pair in active:
                    raise ValueError(f'{track.name} 同键重复开启，未先关旧音')
                active[pair] = (seconds, msg.velocity, [(seconds, wheel[msg.channel])])
            elif msg.type in ('note_off', 'note_on'):
                start, velocity, points = active.pop((msg.channel, msg.note))
                notes[track.name].append([start, seconds-start, msg.note, velocity])
                if any(cents for _, cents in points):
                    bends[track.name].append([start, msg.note, points])
        if active:
            raise ValueError(f'{track.name} 存在未结束的音符')
    return notes, bends


def evaluate(title, notes, bends, reference=REF, curves=BENDS):
    # 细分乐器归入合成片段的已知父轨。检查 MIDI 往返时则严格匹配原轨名。
    by_key, contours = defaultdict(list), {}
    for key, events in notes.items():
        family = INSTRUMENTS[key][1] if reference is REF and key in INSTRUMENTS else key
        by_key[family].extend(events)
        for start, pitch, points in bends.get(key, []):
            contours[family, start, pitch] = points
    print(f'\n{title}\n轨名            命中/估计/参考  起音F1  含收音F1 起音ms  时值ms  力度误差  串轨  重复')
    total = np.zeros(6, dtype=int)
    errors, curve_errors = [], []
    drum_hits = Counter()
    for key in dict.fromkeys([*reference, *by_key]):
        target, actual = reference.get(key, []), by_key[key]
        remaining = set(range(len(target)))
        differences = []
        wrong = repeated = offsets = 0
        for start, length, pitch, velocity in sorted(actual):
            def nearby(item):
                return item[2] == pitch and abs(item[0] - start) <= .05
            matches = [i for i in remaining if nearby(target[i])]
            if not matches:
                if any(map(nearby, target)):
                    repeated += 1
                elif key not in PERCUSSION and any(nearby(note) for k, events in reference.items()
                                                    if k != key and k not in PERCUSSION for note in events):
                    wrong += 1
                continue
            i = min(matches, key=lambda j: abs(target[j][0] - start))
            remaining.remove(i)
            a, d, _, v = target[i]
            offsets += int(abs(start+length-a-d) <= max(.05, .2*d))
            if key in PERCUSSION:
                drum_hits[pitch] += 1
            differences.append([abs(start-a)*1000, abs(length-d)*1000, abs(velocity-v)])
            for t, p, points in curves.get(key, []):
                estimate = contours.get((key, start, pitch))
                if (t, p) == (a, pitch) and estimate:
                    grid = np.linspace(a, a+d, 21)
                    diff = np.interp(grid, *np.transpose(points)) - np.interp(grid, *np.transpose(estimate))
                    curve_errors.append(np.mean(abs(diff)))
        stats = len(differences), len(actual), len(target), wrong, repeated, offsets
        total += stats
        errors.extend(differences)
        show(key, stats, differences)
    show('ALL', total, errors)
    original, detected = (Counter(n[2] for k in PERCUSSION for n in data.get(k, []))
                          for data in (reference, by_key))
    print('鼓号 命中/估计/参考', '  '.join(f'GM{p} {drum_hits[p]}/{detected[p]}/{original[p]}'
                                 for p in sorted(original | detected)))
    cents = f'{np.mean(curve_errors):.2f} 音分' if curve_errors else '无匹配'
    print(f'弯音 命中/估计/参考 {len(curve_errors)}/{len(contours)}/{sum(map(len, curves.values()))}，平均绝对误差 {cents}')


def show(key, stats, errors):
    hits, predicted, expected, wrong, repeated, offsets = stats
    f1 = 2*hits / max(1, predicted+expected)
    offset_f1 = 2*offsets / max(1, predicted+expected)
    values = ' '.join(f'{v:7.2f}' for v in np.mean(errors, axis=0)) if errors else '      -       -       -'
    print(f'{key:16}{hits:3}/{predicted:3}/{expected:3}  {f1:.3f}   {offset_f1:.3f} {values} {wrong:5} {repeated:5}')


def main():
    evaluate_tracks()
    model_dir = split.ROOT / 'model'
    for path in (split.model_file, model_dir/'nmp.onnx', model_dir/'mega.ckpt', model_dir/'mega.yaml'):
        if not path.is_file():
            raise FileNotFoundError(f'缺少本地模型 {path.name}')
    torch.manual_seed(7301)
    torch.set_num_threads(4)
    mix, stems, guides = synthesize()
    analysis = analyze(stems, SR)
    analysis.update(models=[], warnings=[])
    notes, bends, _ = score_project.score(stems, {}, analysis, model_dir, estimates=guides)
    evaluate('独立声部直接转谱（含已知鼓组子轨）', notes, bends)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        score_project.write(root, mix, split.separate(mix), '合成回归')
        report = json.loads((root/'解析.json').read_text())
        print('本次模型', ', '.join(report['analysis']['models']))
        evaluate('混音分离后转谱', report['notes'], report['bends'])
        midi, exported = read_midi(root/'估算音符.mid')
        evaluate('导出 MIDI 对照合成原谱', midi, exported)
        evaluate('仅核对 MIDI 写出与读回', midi, exported, report['notes'], report['midiBends'])


if __name__ == '__main__':
    main()
