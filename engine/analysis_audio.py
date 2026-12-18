"""离线估计全曲速度、调性和局部三和弦。输入为六个对齐的分离声部。"""

import numpy as np

_STEMS = ('guitar', 'piano', 'bass', 'drums', 'other', 'vocals')
_NAMES = ('C', 'D♭', 'D', 'E♭', 'E', 'F', 'G♭', 'G', 'A♭', 'A', 'B♭', 'B')
_NOTE = ('速度为全曲估算，可能相差一倍或一半。调性与大、小三和弦按十二平均律估算，'
         '缺少证据的区间留空。置信度为 0–1 的节奏周期性或音高匹配分数，非准确率。'
         '声部活动只反映分轨的信号强弱，可能含串音，不能确认实际乐器。')


def _levels(parts, sr):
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


def _chords(chroma, bass, step, duration, bpm):
    # 用邻近帧合并分解和弦，时间线本身不强制量化到匀速节拍。
    width = round(np.clip(120/bpm if bpm else .9, .55, 1.5)/step)
    width = min(width//2 * 2 + 1, len(chroma))
    window = np.ones(width)/width

    def smooth(features):
        return np.array([np.convolve(p, window, 'same') for p in features.T]).T

    pc, low = smooth(chroma), smooth(bass)
    triads = _profiles([1, 0, 0, 0, .88, 0, 0, .8, 0, 0, 0, 0],
                       [1, 0, 0, .88, 0, 0, 0, .8, 0, 0, 0, 0])
    # 七和弦仍只给出其三和弦骨架。相应七音不作为强烈的调外冲突。
    merged = pc + .2 * low
    minor7 = np.roll(pc, 2, axis=1)
    major7 = np.roll(pc, 1, axis=1)
    seventh = np.column_stack([np.maximum(major7, minor7), minor7])
    power = np.sum(merged**2, axis=1)[:, None]
    norm = np.sqrt(np.maximum(power - .8 * seventh**2, .4 * power))
    fit = (merged @ triads.T) / (norm * np.linalg.norm(triads[0]) + 1e-8)
    scores = fit + .14 * np.tile(low, 2)
    best = scores.argmax(axis=1)
    frame = np.arange(len(pc))
    confidence = fit[frame, best]
    third = pc[frame, (best + np.where(best < 12, 4, 3)) % 12]
    root = pc[frame, best % 12] + .35 * low[frame, best % 12]
    fifth = merged[frame, (best + 7) % 12]
    weak = ((confidence < .75) | (third < .075) | (root < .095) |
            (np.maximum(fifth, seventh[frame, best]) < .04) |
            (pc.sum(axis=1) < .45) | (pc.max(axis=1) > pc.sum(axis=1) * .76))
    best[weak] = -1
    boundaries = np.r_[0, np.flatnonzero(np.diff(best)) + 1, len(best)]
    chords = []
    for a, b in zip(boundaries, boundaries[1:]):
        label = best[a]
        if label < 0 or (b-a)*step < .36:
            continue
        name = _NAMES[label % 12] + ('m' if label >= 12 else '')
        start = round(max(0., float(a-.5)*step), 3)
        end = round(min(duration, float(b-.5)*step) if b < len(best) else duration, 3)
        conf = round(float(confidence[a:b].mean()), 2)
        if chords and chords[-1]['name'] == name and start - chords[-1]['end'] < .32:
            chords[-1]['end'] = end
            chords[-1]['confidence'] = min(conf, chords[-1]['confidence'])
        else:
            chords.append(dict(start=start, end=end, name=name, confidence=conf))
    return chords


def analyze(parts, sr=44100):
    """返回可直接序列化的分析结果。时间为秒，rmsDb 为输入声部的 dBFS。"""
    if not np.isfinite(sr) or sr < 8000:
        raise ValueError('采样率过低或无效。')
    signals = _levels(parts, sr)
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
