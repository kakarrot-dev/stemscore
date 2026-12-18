"""只从有录音证据的片段提取演奏控制和待听位置。"""
import numpy as np

from transcribe import PERCUSSION, PIANOS


def bass_program(audio, events, sr):
    """有多次低音拨弦的录音证据才用 GM 32，否则保留低音提琴 GM 43。"""
    if sr < 4000:
        return 43
    # 固定比较前 600 ms 内的首、中、尾三窗，不把不同音长或收键静音当衰减。
    size = round(.12 * sr)
    window = np.hanning(size)
    hz = np.fft.rfftfreq(size, 1/sr)
    ratios = []
    matches = end = 0
    for start, duration, pitch, velocity in events:
        if not (23 <= pitch <= 43 and duration >= .6 and velocity >= 55):
            continue
        pos = round(start * sr)
        if pos < end or pos + 5*size > audio.shape[1]:
            continue
        frames = audio[:, pos:pos+5*size].reshape(2, 5, size)[:, ::2]
        first, middle, last = np.einsum('ctn,ctn->t', frames, frames, dtype=np.float64)
        if first < 2*size*1e-8:
            continue
        end = pos + 5*size
        ratios.append(last / first)
        # 排除断音、渐强及明显二次起音。所有比值按能量计算。
        if not (.01*first < last < .8*first and .01*first < middle < 1.12*first and last < 2*middle):
            continue
        spectrum = (np.abs(np.fft.rfft(frames * window))**2).sum(axis=(0, 1))
        total = spectrum.sum()
        f0 = 440 * 2**((pitch-69) / 12)
        # 同时要求基频突出、重心低于 100 Hz 且 1 kHz 以上能量低于约 −35 dB。
        if (hz @ spectrum < 100 * total and spectrum[hz >= 1000].sum() < .0003 * total
                and spectrum[np.abs(hz-f0) <= 1.5*sr/size].sum() > .25 * total):
            matches += 1
    if matches >= 8 and 3*matches >= 2*len(ratios) and np.median(ratios) < .63:
        return 32
    return 43


def _levels(audio, sr):
    # 每 100 ms 一个立体声 RMS。分批计算，避免为长曲再分配整轨内存。
    hop = round(sr / 10)
    blocks = audio[:, :audio.shape[1] // hop * hop].reshape(2, -1, hop)
    return np.sqrt(np.einsum('ijk,ijk->ij', blocks, blocks, dtype=np.float64) / hop)


def _fundamental(frames, sr, pitch):
    """立体声分开投影到目标基频，避免反相信号被消掉。"""
    size = frames.shape[-1]
    hz = 440 * 2**((pitch-69)/12)
    window = np.hanning(size)
    kernel = np.exp(-2j*np.pi*hz*np.arange(size)/sr) * window
    coeff = np.einsum('ctn,n->ct', frames, kernel) * (2 / window.sum())
    return np.linalg.norm(coeff, axis=0)


def _shared_tail(audio, sr, first, pitches):
    """多个独立基频在收音后仍存在，且随后同步衰止，才视为共同延音。"""
    # 每 40 ms 取一个 160 ms 窗，前两帧为收音前基准，最多核听约一秒。
    hop = round(sr * .04)
    start = round(first * sr) - 4*hop
    if start < 0 or start + 12*hop > audio.shape[1]:
        return None
    # 八度、十二度和分辨率以内的邻音，可能只是低音的泛音或同一基频。
    hz = 440 * 2**((np.asarray(pitches) - 69) / 12)
    distance = np.abs(hz - np.rint(hz / hz.min()) * hz.min())
    if distance.max() < max(sr/(2*hop), .05*hz.min()):
        return None
    sound = audio[:, start:start+27*hop]
    frames = np.lib.stride_tricks.sliding_window_view(sound, 4*hop, axis=1)[:, ::hop]
    level = np.sqrt(np.mean(np.sum(frames[:, :2]**2, axis=0)))
    stops = []
    for pitch in pitches:
        amp = _fundamental(frames, sr, pitch)
        ref = amp[:2].mean()
        if ref < max(1e-5, .12*level):
            return None
        # 要求持续后明显衰减。忽略单帧波动，排除起音后立刻消失的干音与重新敲击。
        drops = np.flatnonzero((amp[4:-1] < .38*amp[1:-4]) & (amp[5:] < .38*amp[1:-4]))
        if not len(drops):
            return None
        cut = int(drops[0]) + 4
        if cut < 7 or amp[2:cut-1].min() < ref*.28 or amp[2:cut-1].max() > ref*1.6:
            return None
        stops.append(cut)
    if max(stops) - min(stops) > 2:
        return None
    # 在首个衰止窗中心前一帧放开，避免拖长不确定的尾部。
    return first + (min(stops)-3) * hop / sr


def _sustain(audio, sr, notes):
    """只补有共同余音证据的短踏板；不按节拍猜测，也不改变原始按键时值。"""
    endings = sorted((round(t+d, 6), t, p) for t, d, p, _ in notes)
    onsets = np.array([n[0] for n in notes])
    events = []
    i = 0
    while i < len(endings):
        first = endings[i][0]
        left = i
        while i < len(endings) and endings[i][0] <= first + .075:
            i += 1
        group = endings[left:i]
        if len(group) < 2 or any(end-start < .18 for end, start, _ in group):
            continue
        if left and endings[left-1][0] >= first-.04:
            continue
        pitches = [p for _, _, p in group]
        stop = _shared_tail(audio, sr, first, pitches)
        if stop is None or stop - group[-1][0] < .15:
            continue
        # CC64 作用于整个通道，不能延长未核实的收音或跨越同键复击。
        if i < len(endings) and endings[i][0] <= stop + .04:
            continue
        a, b = np.searchsorted(onsets, [first-.04, stop+.01])
        if any(n[2] in pitches for n in notes[a:b]):
            continue
        events.extend([[round(first-.03, 6), 64, 127], [round(stop, 6), 64, 0]])
    return events


def _expression(audio, sr, notes, level):
    """只对前后均无重叠的长音记录缓慢起伏，结束时释放通道表情。"""
    events = []
    hop = round(sr / 10)
    end = 0.
    for i, (on, length, pitch, _) in enumerate(notes):
        off = on + length
        alone = end <= on and (i + 1 == len(notes) or notes[i+1][0] > off + .01)
        end = max(end, off)
        if not alone or length < 1.2:
            continue
        start = int(np.ceil(on * 10)) + 1
        segment = level[start:int(off * 10) - 1]
        if len(segment) < 7:
            continue
        smooth = np.convolve(segment, [.25, .5, .25], 'valid')
        peak = smooth.max()
        if peak < 1e-5 or not .04 * peak <= smooth.min() <= .65 * peak:
            continue
        # 声部里的其他乐器也会改变总电平。只有本音基频的包络跟随时才记录表情。
        frames = audio[:, start*hop:(start+len(segment))*hop].reshape(2, -1, hop)
        tone = np.convolve(_fundamental(frames, sr, pitch), [.25, .5, .25], 'valid')
        ratio = np.median(tone / smooth)
        if ratio < .2 or np.percentile(abs(tone / ratio - smooth), 90) > .15 * peak:
            continue
        # 保留起音力度，避免按同一个包络做第二次大幅衰减。
        values = np.rint(64 + 63 * np.sqrt(smooth / peak)).astype(int)
        previous = 127
        for j, v in enumerate(values):
            if abs(v - previous) >= 4:
                seconds = on if j == 0 else (start + j + 1.5) / 10
                events.append([round(seconds, 6), 11, int(v)])
                previous = v
        if previous != 127:
            events.append([round(off, 6), 11, 127])
    return events


def controllers(parts, notes, sr, residual):
    """[秒, CC, 数值]。共用鼓通道、补充轨或电平不稳定时不推测混音。"""
    controls, volumes = {}, {}
    for key, events in notes.items():
        if key in PERCUSSION or key in residual or not events:
            continue
        rms = _levels(parts[key], sr)
        level = np.hypot(*rms)
        if not level.size or level.max() < 1e-5:
            continue
        active = level > .12 * level.max()
        if active.sum() < 5:
            continue
        volumes[key] = float(np.percentile(level[active], 85))
        left, right = rms[:, active]
        balance = (right - left) / (right + left)
        pan = float(np.median(balance))
        cc = []
        if abs(pan) >= .08 and np.percentile(abs(balance - pan), 85) < .12:
            cc.append([0., 10, round(64 + 63 * pan)])
        if key in PIANOS:
            cc.extend(_sustain(parts[key], sr, events))
        if key in {'strings', 'violin', 'viola', 'cello', 'synth', 'flute', 'brass', 'woodwind'}:
            cc.extend(_expression(parts[key], sr, events, level))
        if cc:
            controls[key] = cc
    if len(volumes) > 1:
        peak = max(volumes.values())
        for key, volume in volumes.items():
            # 轨间平衡只作温和补偿，留出不同音源响应曲线的余量。
            value = round(max(50., 105 + 7 * np.log2(volume / peak)))
            controls.setdefault(key, []).insert(0, [0., 7, value])
    return controls


def _repeat_differences(events, level, analysis):
    """对比重复段的开头三小节。只有录音仍有声、谱面却空白时才提示。"""
    down = analysis.get('downbeats', [])
    starts = {}
    onsets = np.array([n[0] for n in events])
    endings = np.maximum.accumulate([n[0]+n[1] for n in events])
    cutoff = max(.18*level.max(), 1e-5)
    for time, label in analysis.get('cues', []):
        name = label.removesuffix('（重复）')
        index = int(np.searchsorted(down, time))
        if index + 3 >= len(down):
            continue
        if name not in starts:
            starts[name] = index
            continue
        for j in range(3):
            a, b = starts[name] + j, index + j
            x, y = down[a:a+2]
            u, v = down[b:b+2]
            if not .8 < (v-u)/(y-x) < 1.25:
                continue
            left, right = np.searchsorted(onsets, [x, y])
            for start, duration, *_ in events[left:right]:
                if duration < .12:
                    continue
                pos = u + (start-x) * (v-u)/(y-x)
                i = np.searchsorted(onsets, pos+.09, side='right')
                if i and endings[i-1] >= pos-.09:
                    continue
                section = level[int(pos*10):int(pos*10)+2]
                if section.size and section.max() > cutoff:
                    yield round(pos, 4)
                    break


def review_points(parts, notes, sr, analysis):
    """标记有声空白与可能串轨的同音。仅提示核听，不按和弦或重复段落补音。"""
    points, pitches = [], {}
    for key, events in notes.items():
        if key in PERCUSSION or not events:
            continue
        if key not in analysis.get('residual', []):
            level = np.hypot(*_levels(parts[key], sr))
            if level.size:
                audible = level > max(.2 * level.max(), 1e-5)
                for on, length, *_ in events:
                    audible[max(0, int(on*10)-1):int((on+length)*10)+2] = False
                edges = np.flatnonzero(np.diff(np.r_[False, audible, False]))
                repeated = list(_repeat_differences(events, level, analysis))
                points.extend([s, key, '重复段演奏不同，核对变奏或漏音'] for s in repeated)
                for a, b in edges.reshape(-1, 2):
                    if b - a >= 5 and not any(a/10 <= s < b/10 for s in repeated):
                        points.append([int(a)/10, key, '有声片段未记谱'])
        for on, length, pitch, velocity in events:
            pitches.setdefault(pitch, []).append((on, key, length, velocity))
    for group in pitches.values():
        group.sort()
        for previous, current in zip(group, group[1:]):
            a, first, d, v = previous
            b, second, e, w = current
            if first != second and b-a <= .035 and min(d, e) >= .12 and min(v, w) < .65 * max(v, w):
                points.append([a if v < w else b, first if v < w else second, '跨轨同音，核对齐奏或串音'])
    return sorted(points)
