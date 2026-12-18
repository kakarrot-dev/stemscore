"""离线估计速度、调性、和弦及重复乐段。输入为六个对齐的分离声部。"""

import numpy as np

_STEMS = ('guitar', 'piano', 'bass', 'drums', 'other', 'vocals')
_NAMES = ('C', 'D♭', 'D', 'E♭', 'E', 'F', 'G♭', 'G', 'A♭', 'A', 'B♭', 'B')
_NOTE = ('估算速度可能相差一倍或一半，变速处可能漏拍。拍号按每拍一个四分音符估算。'
         '重复段落按录音相似度标记。调性与和弦按十二平均律估算，'
         '缺少证据的区间留空。置信度为 0–1 的节奏周期性或音高匹配分数，非准确率。'
         '声部活动只反映分轨的信号强弱，可能含串音，不能确认实际乐器。')


def signal_levels(parts, sr):
    """100 ms 内的交流电平可保留短暂出现的声部，同时排除直流偏移。"""
    block = round(sr / 10)
    rms, loud = {}, {}
    for name in _STEMS:
        x = parts[name]
        if x.ndim != 2 or x.shape[0] != 2 or x.shape != parts['drums'].shape:
            raise ValueError('需要六个长度一致的双声道音轨。')
        total = 0.
        loud[name] = 0.
        for i in range(0, x.shape[1], 200 * block):
            piece = x[:, i:i+200*block]
            if not np.isfinite(piece).all():
                raise ValueError('音轨包含无效采样。')
            complete = piece.shape[1] // block * block
            if complete:
                frames = piece[:, :complete].reshape(2, -1, block)
                power = frames.var(axis=2, dtype=np.float64).mean(axis=0)
                total += power.sum() * block
                loud[name] = max(loud[name], float(power.max()))
            tail = piece[:, complete:]
            if tail.shape[1]:
                energy = tail.var(axis=1, dtype=np.float64).mean() * tail.shape[1]
                total += energy
                loud[name] = max(loud[name], float(energy / block))
        rms[name] = round(10 * np.log10(max(1e-12, total / max(1, x.shape[1]))), 1)
    # 取最响的 100 ms 窗，绝对门限 −70 dBFS，相对门限为最强声部以下 32 dB。
    threshold = max(1e-7, max(loud.values()) * 10 ** (-32/10))
    return {k: dict(active=loud[k] >= threshold, rmsDb=float(rms[k])) for k in _STEMS}


def _mono(x, stride):
    # 只取低中频用于分析，先做分块平均。反相立体声改取单边，避免抵消。
    out = np.empty(x.shape[1] // stride, dtype=np.float32)
    for i in range(0, len(out), 131072):
        chunk = x[:, i*stride:(i+131072)*stride]
        left, right = chunk[:, :chunk.shape[1] // stride * stride].reshape(2, -1, stride).mean(2)
        mid = (left + right) * .5
        out[i:i+len(mid)] = left if mid.std() < .1 * left.std() else mid
    return out


def _spectra(x, size, hop, fft):
    # 按批生成，避免长音频一次性展开全部频谱。
    signal = np.pad(x, (size // 2, size - size // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(signal, size)[::hop]
    window = np.hanning(size).astype('f')
    for i in range(0, len(frames), 256):
        yield np.abs(np.fft.rfft(frames[i:i+256] * window, n=fft))


def _tempo(x, sr):
    """分频带统计起音，再比较候选拍长及其倍数上的自相关。"""
    hop = round(.01 * sr)
    fps = sr / hop
    if len(x) < 3 * sr:
        return None, 0.
    fft = 2 ** (4 * hop - 1).bit_length()
    edges = np.searchsorted(np.fft.rfftfreq(fft, 1/sr), [0, 120, 300, 700, 1500])
    bands = np.vstack([np.sqrt(np.add.reduceat(s*s, edges, axis=1))
                       for s in _spectra(x, 4*hop, hop, fft)])
    scale = np.percentile(bands, 98, axis=0) + .03 * bands.max() + 1e-9
    onset = np.maximum(0, np.diff(bands, axis=0)) / scale
    envelope = np.convolve(onset.sum(axis=1), [.3, .7, 1., .7, .3], 'same')
    peak = np.percentile(envelope, 99)
    if peak < max(.08, 2 * np.median(envelope)) or (envelope > peak * .5).sum() < 10:
        return None, 0.
    envelope = np.minimum(envelope, peak * 1.5)
    envelope -= np.convolve(envelope, np.ones(35)/35, 'same')
    fft = 2 ** (2*len(envelope)-1).bit_length()
    corr = np.fft.irfft(abs(np.fft.rfft(envelope, n=fft)) ** 2)
    corr /= max(1e-9, corr[0])
    # 搜索 55–195 BPM，至少能观察四拍。长短拍的评分都用相同的细分步长。
    ticks = 20
    fastest = np.ceil(60*fps*ticks / 195)
    slowest = np.floor(min(60*fps/55, len(envelope)/4) * ticks)
    lags = np.arange(fastest, slowest+1) / ticks
    scores = np.zeros_like(lags)
    for multiple, weight in enumerate([.52, .28, .12, .08], 1):
        # 峰顶抛物线插值，避免将拍长取整到 10 ms。
        lag = lags * multiple
        k = np.rint(lag).astype(int)
        d = lag - k
        scores += weight * (corr[k] + .5*d*(corr[k+1] - corr[k-1]) +
                            .5*d*d*(corr[k+1] + corr[k-1] - 2*corr[k]))
    # 只有周期性不够鲜明时才向常用速度稍作偏置。
    prior = np.exp(-.28 * np.log2(60*fps / (lags*110)) ** 2)
    i = scores.argmax() if scores.max() >= .8 else (scores * prior).argmax()
    if scores[i] < .18 or corr[round(lags[i])] < .12:
        return None, 0.
    return round(float(60*fps / lags[i]), 1), round(min(1., float(scores[i])), 2)


def _chroma(x, sr, hop, bass=False):
    """峰值插值后按半音折叠，排除宽带噪声以及很弱的旁瓣。"""
    size = 4 * hop
    fft = 2 ** (2*size - 1).bit_length()
    lo, hi = (29, 200) if bass else (65, 1350)
    start, end = round(lo * fft/sr), round(hi * fft/sr)
    chroma = []
    for mag in _spectra(x, size, hop, fft):
        center = mag[:, start:end]
        threshold = np.maximum(.09 * center.max(axis=1), 4.0 * center.mean(axis=1))
        row, col = np.where((center > threshold[:, None]) &
                            (center > mag[:, start-1:end-1]) & (center >= mag[:, start+1:end+1]))
        col += start
        a, b, c = mag[row, col-1], mag[row, col], mag[row, col+1]
        offset = .5 * (a - c) / (a + c - 2*b - 1e-9)
        hz = (col + offset) * sr/fft
        midi = 69 + 12*np.log2(hz / 440)
        note = np.rint(midi).astype(int)
        weight = b * np.exp(-3 * (midi - note) ** 2) / np.sqrt(np.maximum(hz, 150)/150)
        # 三、五次泛音常把单个低音误判成大三和弦。
        for harmonic in (3, 5):
            lower = mag[row, np.rint(col / harmonic).astype(int)]
            weight[lower > 1.7*b] *= .2
        pc = np.zeros((len(mag), 12))
        np.add.at(pc, (row, note % 12), weight)
        chroma.append(pc)
    pc = np.vstack(chroma)
    strength = pc.sum(axis=1)
    floor = max(.018 * np.percentile(strength, 99), .001 * strength.max(), .0001*size)
    pc[strength < floor] = 0
    return pc / np.maximum(strength[:, None], floor)


def _profiles(major, minor):
    return np.array([np.roll(profile, i) for profile in (major, minor)
                     for i in range(12)], dtype=float)


def _key(chroma, bass):
    if np.count_nonzero(chroma.sum(axis=1)) < 35:
        return None, 0.
    profile = _profiles([6, 0, 2.5, 0, 4.5, 3.2, .2, 5, .3, 3, 1, 2],
                        [6, 0, 2.5, 5, 0, 3.4, .2, 5, 3.3, .2, 3, 1.3])
    pitch = (chroma + .22 * bass).sum(axis=0)
    if np.count_nonzero(pitch >= .1 * pitch.max()) < 5:
        return None, 0.
    pitch -= pitch.mean()
    profile -= profile.mean(axis=1, keepdims=True)
    fit = (profile @ pitch) / (np.linalg.norm(profile, axis=1) * np.linalg.norm(pitch) + 1e-12)
    runner, best = np.argsort(fit)[-2:]
    margin = fit[best] - fit[runner]
    if fit[best] < .62 or margin < .035:
        return None, 0.
    confidence = fit[best] * (.6 + .4 * min(1., margin / .2))
    return _NAMES[best % 12] + (' 大调' if best < 12 else ' 小调'), round(float(confidence), 2)


# 音程依次为三音（挂留和弦取二音或四音）和可选的附加音。
_QUALITIES = (
    ('', 4, None), ('m', 3, None), ('sus2', 2, None), ('sus4', 5, None),
    ('7', 4, 10), ('maj7', 4, 11), ('m7', 3, 10), ('add9', 4, 2), ('madd9', 3, 2),
)


def _runs(labels):
    cuts = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    return zip(cuts, cuts[1:])


def _inversions(bass, root, tones, step):
    """只在独立贝斯轨持续奏出和弦内音时标记转位，忽略短经过音和低音缺口。"""
    dominant = np.argmax(bass, axis=1)
    stable = (bass.max(axis=1) >= .52) & np.isin((dominant - root) % 12, tones)
    dominant[~stable] = root
    for a, b in _runs(dominant):
        if (b-a)*step < .6:
            dominant[a:b] = root
    for a, b in _runs(dominant):
        if (b-a)*step < .36 and a == 0 and b < len(bass):
            dominant[:b] = dominant[b]
        elif (b-a)*step < .36 and a:
            dominant[a:b] = dominant[a-1]
    for a, b in _runs(dominant):
        yield a, b, '' if dominant[a] == root else '/' + _NAMES[dominant[a]]


def _chords(chroma, bass, step, duration, bpm):
    # 用邻近帧合并分解和弦，时间线本身不强制量化到匀速节拍。
    width = round(np.clip(120/bpm if bpm else .9, .55, 1.5)/step)
    width = min(width//2 * 2 + 1, len(chroma))
    window = np.hanning(width + 2)[1:-1]
    window /= window.sum()

    def smooth(features):
        return np.array([np.convolve(p, window, 'same') for p in features.T]).T

    pc, low = smooth(chroma), smooth(bass)
    merged = pc + .15 * low
    norm = np.linalg.norm(merged, axis=1, keepdims=True)
    fifth = np.roll(merged, -7, axis=1)
    strength = pc.sum(axis=1)
    active = (strength >= .45) & (pc.max(axis=1) <= strength * .76)
    root_ok = (pc + .35 * low >= .095) & active[:, None]
    # 附加音须在原始帧中持续与和弦共存，避免把换和弦时平滑窗内的两组音拼成七和弦。
    rich = np.count_nonzero(chroma + .25 * bass > .07, axis=1) >= 4
    support = smooth((chroma > .085) & rich[:, None])
    best = np.full(len(pc), -1)
    confidence = np.zeros(len(pc))
    score = np.zeros(len(pc))
    for i, (suffix, interval, extra) in enumerate(_QUALITIES):
        third = np.roll(pc, -interval, axis=1)
        valid = root_ok & (third >= .075) & (fifth >= .04)
        dot = merged + .88 * np.roll(merged, -interval, axis=1) + .8 * fifth
        power = 1 + .88**2 + .8**2
        # 两种挂留可能含完全相同的音级，贝斯提供根音线索。证据相近时优先三和弦。
        penalty = .025 if suffix.startswith('sus') else 0.
        if extra:
            valid &= (np.roll(pc, -extra, axis=1) >= .1) & (np.roll(support, -extra, axis=1) >= .4)
            dot += .8 * np.roll(merged, -extra, axis=1)
            power += .8**2
            penalty = .035
        fit = dot / (np.sqrt(power) * norm + 1e-8)
        scores = np.where(valid & (fit >= .75), fit + .07 * low - penalty, 0.)
        roots = scores.argmax(axis=1)
        values = scores.max(axis=1)
        rows = np.flatnonzero(values > score)
        best[rows] = 12 * i + roots[rows]
        score[rows] = values[rows]
        confidence[rows] = fit[rows, roots[rows]]
    chords = []
    for a, b in _runs(best):
        label = best[a]
        if label < 0 or (b-a)*step < .36:
            continue
        root = label % 12
        suffix, interval, extra = _QUALITIES[label // 12]
        for left, right, slash in _inversions(low[a:b], root, (interval, 7, extra or 0), step):
            name = _NAMES[root] + suffix + slash
            start = round(max(0., float(a+left-.5)*step), 3)
            end = round(float(a+right-.5)*step if a+right < len(best) else duration, 3)
            conf = round(float(confidence[a+left:a+right].mean()), 2)
            if chords and chords[-1]['name'] == name and start - chords[-1]['end'] < .32:
                chords[-1]['end'] = end
                chords[-1]['confidence'] = min(conf, chords[-1]['confidence'])
            else:
                chords.append(dict(start=start, end=end, name=name, confidence=conf))
    return chords


def _bar_features(parts, sr, edges):
    """以实测小节为单位比较音高分布和六轨的相对响度，避免长曲生成逐帧相似度矩阵。"""
    stride = max(1, int(sr // 6000))
    rate = sr / stride
    hop = round(.1 * rate)
    samples = np.rint(edges * sr).astype(int)
    levels = np.zeros((len(edges), len(_STEMS)))
    pitched = np.zeros(parts['drums'].shape[1] // stride, dtype='f')
    for column, name in enumerate(_STEMS):
        for i, (a, b) in enumerate(samples):
            x = parts[name][:, a:b]
            levels[i, column] = np.sqrt(np.einsum('ij,ij->', x, x) / x.size)
        if name != 'drums' and levels[:, column].max() > .0003:
            pitched += _mono(parts[name], stride)
    chroma = _chroma(pitched, rate, hop)
    accumulated = np.vstack([np.zeros(12), chroma.cumsum(axis=0)])
    left, right = np.rint(edges.T * rate/hop).astype(int).clip(0, len(chroma))
    tones = accumulated[right] - accumulated[left]

    def normalized(features):
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-9)

    features = np.column_stack([.8 * normalized(tones), .6 * normalized(levels)])
    features[tones.sum(axis=1) < .4 * (right-left)] = 0
    return features


def _section_starts(features):
    """找前后数小节配器或和声有持续变化的位置，也保留完整重复的乐句。"""
    n = len(features)
    if n < 7:
        return []
    change = np.zeros(n)
    for i in range(4, n-2):
        width = min(4, i, n-i)
        left = features[i-width:i].mean(axis=0)
        right = features[i:i+width].mean(axis=0)
        change[i] = np.linalg.norm(left - right)
    # 只比较有完整起始三小节的四小节乐句。末尾未检测到下一重拍时末小节不参与。
    phrases = np.array([features[i:i+3] for i in range(0, n-2, 4)])
    flattened = phrases.reshape(len(phrases), -1)
    similarity = flattened @ flattened.T / 3
    np.fill_diagonal(similarity, 0.)
    repeated = similarity.max(axis=1) >= .9
    for i in range(1, len(phrases)):
        if not (repeated[i] or repeated[i-1]):
            continue
        # 反复出现的和声进行和单一和弦的延续要分开处理。
        if (similarity[i, i-1] < .8 or
                (similarity[i, i-1] >= .9 and np.linalg.norm(phrases[i, 0] - phrases[i, 1:]) > .5)):
            change[i*4] += 1
    starts = [0]
    for i in np.argsort(-change):
        if change[i] < .65:
            break
        if all(abs(i - start) >= 4 for start in starts):
            starts.append(int(i))
    return sorted(starts) if len(starts) > 1 else []


def _bar_tempos(tempo_map, down, runs, meter):
    """只在连续实测小节内微调速度。保留小节内部的相对变速和未确认区间的原始速度。"""
    if not tempo_map:
        return []
    starts, speeds = np.asarray(tempo_map, dtype=float).T
    bars = np.concatenate(runs)
    times = np.unique(np.r_[starts, down[bars], down[bars+1]])
    rates = speeds[np.searchsorted(starts, times, side='right') - 1]
    for bar in bars:
        a, b = np.searchsorted(times, down[bar:bar+2])
        beats = np.dot(np.diff(times[a:b+1]), rates[a:b]) / 60
        # 漏拍或倍速误判不能靠拉伸整小节掩盖。
        if abs(beats - meter) <= .12 * meter:
            rates[a:b] *= meter / beats
    result = []
    for sec, rate in zip(times, rates):
        if not result or round(60e6 / rate) != round(60e6 / result[-1][1]):
            result.append([float(sec), float(rate)])
    return result


def enrich_structure(analysis, parts, sr):
    """只按连续、稳定的实测重拍推断常见拍号和段落，不外推弱起或移动音符。"""
    analysis.update(meter=None, firstDownbeat=None, cues=[], gridTempoMap=[])
    beats = np.asarray(analysis.get('beats', []), dtype=float)
    down = np.asarray(analysis.get('downbeats', []), dtype=float)
    if (len(down) < 4 or not len(beats) or not np.isfinite(beats).all() or not np.isfinite(down).all()
            or beats[0] < 0 or np.any(np.diff(beats) <= 0)):
        return
    indices = np.searchsorted(beats, down)
    if (np.any(indices >= len(beats)) or np.any(np.diff(indices) <= 0)
            or np.any(np.abs(beats[indices] - down) > .001)):
        return
    counts = np.diff(indices)
    meter = max((3, 4), key=lambda m: np.count_nonzero(counts == m))
    # 偶发漏拍不参与判断。出现连续的另一种拍号时，全曲不套用单一拍号。
    if any(b-a >= 2 and counts[a] != meter and counts[a] in (3, 4) for a, b in _runs(counts)):
        return
    candidates = np.flatnonzero(counts == meter)
    gaps = np.diff(beats)[indices[candidates, None] + np.arange(meter)]
    stable = ((gaps.min(axis=1) >= .2) & (gaps.max(axis=1) <= 2.)
              & (gaps.max(axis=1) <= 1.4 * gaps.min(axis=1)))
    bars = candidates[stable]
    if len(bars) < .75 * len(counts):
        return
    runs = np.split(bars, np.flatnonzero(np.diff(bars) != 1) + 1)
    runs = [run for run in runs if len(run) >= 3]
    if not runs:
        return
    analysis.update(meter=[meter, 4], firstDownbeat=float(down[runs[0][0]]),
                    gridTempoMap=_bar_tempos(analysis.get('tempoMap'), down, runs, meter))
    runs = [run for run in runs if len(run) >= 7]
    if not runs or down[-1] > parts['drums'].shape[1] / sr:
        return
    bars = np.concatenate(runs)
    features = _bar_features(parts, sr, np.column_stack([down[bars], down[bars+1]]))
    templates = []
    offset = 0
    for run in runs:
        phrase = features[offset:offset+len(run)]
        offset += len(run)
        for i in _section_starts(phrase):
            opening = phrase[i:i+3]
            if not opening.any(axis=1).all():
                continue
            for j, template in enumerate(templates):
                if (template * opening).sum(axis=1).mean() >= .9:
                    label = chr(65+j) + ' 段（重复）'
                    break
            else:
                if len(templates) >= 26:
                    continue
                label = chr(65+len(templates)) + ' 段'
                templates.append(opening)
            analysis['cues'].append([float(down[run[i]]), label])
    if len(analysis['cues']) == 1:
        analysis['cues'] = []


def analyze(parts, sr=44100):
    """返回可直接序列化的分析结果。时间为秒，rmsDb 为输入声部的 dBFS。"""
    if not np.isfinite(sr) or sr < 8000:
        raise ValueError('采样率过低或无效。')
    signals = signal_levels(parts, sr)
    result = dict(bpm=None, tempoConfidence=0., key=None, keyConfidence=0.,
                  chords=[], signals=signals, note=_NOTE)
    n = parts['drums'].shape[1]
    if n < sr * .5 or not any(v['active'] for v in signals.values()):
        return result
    stride = max(1, int(sr // 6000))
    rate = sr / stride
    hop = round(.1 * rate)
    harmony = np.zeros(n // stride, dtype=np.float32)
    for name in ('piano', 'guitar', 'other'):
        if signals[name]['active']:
            harmony += _mono(parts[name], stride)
    bass = _mono(parts['bass'], stride) if signals['bass']['active'] else None
    bpm, score = None, 0.
    if signals['drums']['active']:
        bpm, score = _tempo(_mono(parts['drums'], stride), rate)
    if bpm is None and (bass is not None or np.any(harmony)):
        bpm, score = _tempo(harmony if bass is None else harmony + bass, rate)
    result.update(bpm=bpm, tempoConfidence=score)
    if np.any(harmony):
        chroma = _chroma(harmony, rate, hop)
        low = np.zeros_like(chroma) if bass is None else _chroma(bass, rate, hop, bass=True)
        key, score = _key(chroma, low)
        result.update(key=key, keyConfidence=score,
                      chords=_chords(chroma, low, hop/rate, n/sr, bpm))
    return result
