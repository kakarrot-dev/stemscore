"""用同族录音核对演奏独立性。只比较声音，不从模型标签、音符或音色号推断轨数。"""
from dataclasses import dataclass

import numpy as np


@dataclass
class _Profile:
    active: np.ndarray
    spectrum: np.ndarray
    timbre: np.ndarray
    spread: float
    pan: float
    pan_spread: float
    peak: float
    phrases: int


def window_similarity(a, b, frames, size, sr):
    """只复核有争议的窗，返回幅度谱相似度和 ±5 ms 内的最大绝对相关。"""
    affinity = np.empty(len(frames))
    correlation = np.empty(len(frames))
    radius = max(1, round(.005*sr))
    # 计算短延迟互相关时补零，避免把一帧末端和开头当作相邻录音。
    nfft = 1 << (size + radius - 1).bit_length()
    for i in range(0, len(frames), 16):
        batch = slice(i, i+16)
        indices = frames[batch, None]*size + np.arange(size)

        def spectrum(audio):
            x = np.take(audio, indices, axis=1, mode='clip')
            x[:, indices >= audio.shape[1]] = 0
            power = np.einsum('cij,cij->i', x, x, dtype=np.float64)
            return np.fft.rfft(x, n=nfft), power

        x, px = spectrum(a)
        y, py = spectrum(b)
        mx, my = np.linalg.norm(x, axis=0), np.linalg.norm(y, axis=0)
        norm = np.linalg.norm(mx, axis=1) * np.linalg.norm(my, axis=1)
        affinity[batch] = np.einsum('ij,ij->i', mx, my) / np.maximum(norm, 1e-12)
        cross = np.fft.irfft((x*y.conj()).sum(axis=0), n=nfft)
        peak = np.maximum(np.abs(cross[:, :radius+1]).max(axis=1),
                          np.abs(cross[:, -radius:]).max(axis=1))
        correlation[batch] = peak / np.maximum(np.sqrt(px*py), 1e-12)
    return affinity, correlation


def _profile(audio, size):
    # 每 100 ms 一帧，与分离时 200 ms 的门限对齐。保留左右声道能量以兼容反相录音。
    count = (audio.shape[1] + size - 1) // size
    bins = min(601, size // 2 + 1)
    window = np.hanning(size).astype('f')
    spectrum = np.zeros((count, bins), dtype='f')
    balance = np.zeros((count, 2), dtype='f')
    decay = np.zeros(count, dtype='f')
    for i in range(0, count, 64):
        block = np.array(audio[:, i*size:(i+64)*size], dtype='f', copy=True)
        if not np.isfinite(block).all():
            raise ValueError('音色分析收到无效采样。')
        if block.shape[1] % size:
            block = np.pad(block, ((0, 0), (0, -block.shape[1] % size)))
        frames = block.reshape(2, -1, size)
        frames -= frames.mean(axis=2, keepdims=True, dtype=np.float64)
        dest = slice(i, i+frames.shape[1])
        power = frames**2
        balance[dest] = np.sqrt(power.mean(axis=2)).T
        first = power[:, :, :size//4].mean(axis=(0, 2))
        last = power[:, :, -size//4:].mean(axis=(0, 2))
        decay[dest] = (first-last) / (first+last+1e-16)
        fft = np.fft.rfft(frames * window, axis=2)[:, :, :bins]
        mag = np.sqrt((np.abs(fft)**2).sum(axis=0))
        mag[:, :3] = 0
        spectrum[dest] = mag / np.maximum(1e-12, np.linalg.norm(mag, axis=1, keepdims=True))
    left, right = balance.T
    level = np.hypot(left, right)
    peak = float(level.max(initial=0))
    # 至少有一个频格集中 4% 的带内能量。排除静音、背景底噪和瞬时宽带毛刺。
    concentration = max(.2, np.sqrt(8 / (bins-3)))
    active = (level > max(1e-5, .05*peak)) & (spectrum.max(axis=1) >= concentration)
    if not active.any():
        return _Profile(active, spectrum, np.zeros(8), 0., 0., 0., peak, 0)

    # 以最强谐波为相对坐标，减少同一乐器换音区造成的音色跳变。
    # 区分低侧能量、主峰、较高次谐波及高频尾部；主峰至少覆盖左右两个频格。
    audible = spectrum[active]
    dominant = audible.argmax(axis=1)
    edges = dominant[:, None] * [.85, 1.15, 1.65, 2.45, 3.6, 5.5]
    edges[:, 0] = np.minimum(edges[:, 0], dominant-2)
    edges[:, 1] = np.maximum(edges[:, 1], dominant+2)
    edges = np.clip(np.rint(edges).astype(int), 1, bins-1)
    # 布尔索引已得到副本，原位累加以控制长曲的临时内存。
    np.square(audible, out=audible)
    np.cumsum(audible, axis=1, out=audible)
    bands = np.take_along_axis(audible, edges, axis=1)
    envelope = np.sqrt(np.maximum(0, np.diff(bands, axis=1, prepend=0., append=1.)))
    features = np.column_stack((envelope, .25*decay[active]))
    timbre = np.median(features, axis=0)
    spread = float(np.median(np.linalg.norm(features-timbre, axis=1)))
    # 至少间隔 300 ms 视为新乐句。另按乐句复核起伏，防止很长的一段主导全曲。
    ticks = np.flatnonzero(active)
    starts = np.r_[0, np.flatnonzero(np.diff(ticks) > 3)+1]
    lengths = np.diff(np.r_[starts, len(ticks)])
    centroids = np.add.reduceat(features, starts, axis=0) / lengths[:, None]
    sustained = centroids[lengths >= 2]
    if len(sustained) > 1:
        variation = np.linalg.norm(sustained-timbre, axis=1)
        spread = max(spread, float(np.percentile(variation, 75)))
    pans = (right[active]-left[active])/(right[active]+left[active])
    pan = float(np.median(pans))
    pan_spread = float(np.percentile(np.abs(pans-pan), 85))
    return _Profile(active, spectrum, timbre, spread, pan, pan_spread, peak, len(starts))


def _longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _compare(a, b, seconds):
    overlap = a.active & b.active
    # 前后各核对一帧，降低短延迟副本或混响尾音被记为独立旋律的可能。
    affinity = np.einsum('ij,ij->i', a.spectrum, b.spectrum)
    ahead = np.einsum('ij,ij->i', a.spectrum[:-1], b.spectrum[1:])
    behind = np.einsum('ij,ij->i', a.spectrum[1:], b.spectrum[:-1])
    affinity[:-1] = np.maximum(affinity[:-1], ahead * b.active[1:])
    affinity[1:] = np.maximum(affinity[1:], behind * b.active[:-1])
    distinct = overlap & (affinity < .68)
    # 对交替片段，再看两个候选交界处是否延续同一个音和它的泛音。
    alone, peer = a.active & ~b.active, b.active & ~a.active
    seams = np.r_[ahead[alone[:-1] & peer[1:]], behind[alone[1:] & peer[:-1]]]
    similarity = float(np.median(seams)) if seams.size else None
    distance = float(np.linalg.norm(a.timbre-b.timbre))
    metrics = dict(simultaneousSeconds=round(float(seconds[overlap].sum()), 3),
                   distinctSeconds=round(float(seconds[distinct].sum()), 3),
                   timbreDistance=round(distance, 3), handoffs=int(seams.size),
                   handoffSimilarity=None if similarity is None else round(similarity, 3))
    if _longest(distinct) >= 3 or distinct.sum() >= max(5, .25*a.active.sum()):
        return True, '同时演奏时存在独立频谱', metrics
    if overlap.sum() >= .6*a.active.sum() and np.median(affinity[overlap]) > .94:
        return False, '与同组声部高度重合', metrics
    if seams.size >= 2 and similarity >= .70 and _longest(alone) < 10:
        return False, '交替短片段延续同一频谱', metrics
    # 轨间差异要超过各自的正常音色起伏。单独的声像差不能证明两个声部。
    stable_pan = max(a.pan_spread, b.pan_spread) < .12 and abs(a.pan-b.pan) > .35
    threshold = .17 if stable_pan else .24
    if distance >= max(threshold, a.spread+b.spread) and _longest(a.active) >= 3:
        return True, '音色差异持续超过组内起伏', metrics
    return False, '同组演奏缺少独立音色证据', metrics


def family_evidence(candidates, sr=44100):
    """核对已经通过录音初筛的同族候选。主候选作参照，附加声部需通过逐对检查。

    independent 表示存在单独保留此演奏的依据，不保证具体乐器型号或演奏者身份。
    """
    if not np.isfinite(sr) or sr < 1000:
        raise ValueError('音色分析采样率无效。')
    size = round(.1*sr)
    profiles, result = {}, {}
    length = None
    for key, audio in candidates.items():
        x = np.asarray(audio)
        if x.ndim != 2 or x.shape[0] != 2 or (length is not None and x.shape[1] != length):
            raise ValueError('同组候选须为等长立体声录音。')
        if length is None:
            length = x.shape[1]
            seconds = np.minimum(size, length - np.arange(0, length, size)) / sr
        p = profiles[key] = _profile(x, size)
        result[key] = dict(independent=False, reason='稳定演奏片段过短',
                           activeSeconds=round(float(seconds[p.active].sum()), 3), phrases=p.phrases,
                           pan=round(p.pan, 3), panSpread=round(p.pan_spread, 3),
                           timbreSpread=round(p.spread, 3))

    keep = []
    for key in sorted(profiles, key=lambda k: (-profiles[k].active.sum(), -profiles[k].peak, k)):
        p, info = profiles[key], result[key]
        if _longest(p.active) < 2:
            continue
        info.update(independent=True, reason='同组主要演奏')
        for other in keep:
            independent, reason, metrics = _compare(p, profiles[other], seconds)
            info.update(independent=independent, reason=reason, comparedTo=other, **metrics)
            if not independent:
                break
        if info['independent']:
            keep.append(key)
    return result
