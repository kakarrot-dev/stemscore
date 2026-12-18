"""先分开人声与伴奏，定轨后核对人声残留和可归还的乐器尾音。"""
import numpy as np

from drums import _add_frames, _smooth, _spectrum
from instruments import _frame_dot, select
from timbre import family_evidence


_STEMS = ('guitar', 'piano', 'bass', 'drums', 'other')


def _power(spectrum):
    return np.sum(np.abs(spectrum) ** 2, axis=0)


def _attenuation(mix, voice, drums, guides, band):
    v = _power(voice)
    m = _power(mix)
    # 两个声道共同判断。局部相位随人声变化的弱副本优先压低。
    cross = _smooth((mix * voice.conj()).sum(axis=0))
    mp = _smooth(m)
    vp = _smooth(v)
    coherence = np.minimum(1., np.abs(cross) ** 2 / (mp * vp + 1e-20))
    # 主唱和和声子轨可能彼此重合，只作佐证，不能从合奏中重复相减。
    if guides:
        support = _smooth(np.maximum.reduce([_power(g) for g in guides]))
        confidence = .65 + .35*np.minimum(1., support / (.25*vp + 1e-16))
    else:
        confidence = 1.
    # 没唱歌时主轨可能只剩很弱的乐器串音，禁止用它在整首曲子里挖频带。
    ratio = v.sum(axis=1) / (m.sum(axis=1) + 1e-9)
    active = np.clip((ratio[2:-2, None] - .001) / .004, 0., 1.)
    percussion = _smooth(_power(drums))
    # 人声只占少数时迅速退出。给鼓组更高权重，保留同时发生的敲击。
    weight = vp**2 / (vp**2 + (1.5*mp + 7*percussion)**2 + 1e-20)
    return .96*active*band*confidence*weight*(.65+.35*coherence)


def clean_accompaniment(parts, sr=44100):
    """返回同长度的 float32 立体声伴奏。没有人声参考时直接合并前五轨。"""
    if not np.isfinite(sr) or sr <= 0:
        raise ValueError('采样率必须为正数。')
    sources = {}
    for key in (*_STEMS, 'vocals', 'lead-vocal', 'back-vocal'):
        if key not in _STEMS and key not in parts:
            continue
        x = np.asarray(parts[key], dtype=np.float32)
        if x.ndim == 1:
            x = x[None]
        if (x.ndim != 2 or x.shape[0] not in (1, 2)
                or (sources and x.shape[-1] != sources['guitar'].shape[-1])):
            raise ValueError(f'{key} 音轨长度或声道数异常。')
        if not np.isfinite(x.max(initial=0)) or not np.isfinite(x.min(initial=0)):
            raise ValueError(f'{key} 含无效采样。')
        sources[key] = np.broadcast_to(x, (2, x.shape[-1]))
    output = np.zeros_like(sources['guitar'], order='C')
    if 'vocals' not in sources or not np.any(sources['vocals']):
        for key in _STEMS:
            output += sources[key]
        return output

    n = output.shape[-1]
    hop = max(8, round(512*sr/44100))
    size = 4*hop
    window = np.hanning(size+1)[:-1].astype('f')
    hz = np.fft.rfftfreq(size, 1/sr)[1:-1].astype('f')
    band = np.clip((hz-80)/80, 0., 1.) * np.clip((11500-hz)/3500, 0., 1.)
    frames = (n + hop - 1)//hop + 3
    for start in range(0, frames, 128):
        count = min(128, frames-start)
        # 四帧重叠，前后各留两帧给平滑。每块只写一次原始干声，重叠区只累加差量。
        left, right = (start-5)*hop, (start+count+2)*hop
        low, high = max(0, left), min(n, right)
        base = sum(sources[k][:, low:high] for k in _STEMS)
        a, b = min(n, start*hop), min(n, (start+count)*hop)
        output[:, a:b] = base[:, a-low:b-low]

        def fft(track):
            return _spectrum(track, left, right, window, hop)

        v = fft(sources['vocals'])
        x = _spectrum(base, left-low, right-low, window, hop)
        guides = [fft(sources[k]) for k in ('lead-vocal', 'back-vocal') if k in sources]
        weight = _attenuation(x, v, fft(sources['drums']), guides, band)
        # 仅将需要抑制的差量反变换。没有人声证据的片段与原五轨求和逐样本相同。
        removed = x[:, 2:-2]
        removed[:, :, 1:-1] *= weight
        removed[:, :, [0, -1]] = 0.
        _add_frames(output, -removed, start, window, hop)
    return output


def _ramp(value, low, high):
    return np.clip((value - low) / (high - low), 0., 1.)


def _cross(a, b):
    return _smooth((a * b.conj()).sum(axis=0))


def _energy(spectrum):
    return _smooth(_power(spectrum))


def _project_group(parent, candidates, sr):
    """用同相分量决定可分给各候选的比例。左右声道共用权重，避免改变声像。"""
    hop = round(512*sr/44100)
    window = np.hanning(4*hop+1)[:-1].astype('f')
    frames = (parent.shape[1]+hop-1)//hop + 3
    outputs = {k: np.zeros_like(parent) for k in candidates}
    for start in range(0, frames, 128):
        count = min(128, frames-start)
        left, right = (start-5)*hop, (start+count+2)*hop
        group = _spectrum(parent, left, right, window, hop)
        energy = _energy(group)
        weights = {}
        for key, audio in candidates.items():
            estimate = _spectrum(audio, left, right, window, hop)
            share = _cross(estimate, group).real / np.maximum(energy, 1e-16)
            weights[key] = np.clip(share, 0, 1)
        # 未解释的频格留给余量。没有候选时不能把微弱噪声放大到整组电平。
        total = np.maximum(1., sum(weights.values()))
        for key, weight in weights.items():
            mask = np.pad(weight/total, ((0, 0), (1, 1)), mode='edge')
            _add_frames(outputs[key], group[:, 2:-2]*mask, start, window, hop)
    return outputs


def _release(anchor, rest, sr, overlap):
    """只沿截断处已有的泛音延伸，遇到新起音或静音即停。"""
    hop = round(512*sr/44100)
    window = np.hanning(4*hop+1)[:-1].astype('f')
    # 按时间正向或反向传入，anchor 的末端始终紧贴缺口。
    last = np.fft.rfft(anchor[:, -len(window):]*window)
    reference = _power(last)
    k = reference.argmax()
    peak = reference[k]
    if not 0 < k < len(reference)-1 or peak < .04*reference.sum() or peak < 1e-10:
        return None
    bands = _ramp(reference / peak, .0005, .005)
    n = rest.shape[1]
    frames = (n+hop-1)//hop+3
    spectrum = _spectrum(rest, -3*hop, frames*hop, window, hop)
    power = _power(spectrum)
    # 仅用窗完全落在余量中的帧判断延续性，边界的补零不能当成新起音。
    first = 3 + overlap//hop
    levels = (power @ bands)[first:n//hop]
    if len(levels) < 2:
        return None
    # 即使音高一样，换了声像或相位突然翻转也不能算上一个音的延续。
    # 用 Hann 窗主峰相邻两格插值，预测相隔一个窗长的主峰相位。
    low, center, high = np.sqrt(reference[k-1:k+2])
    offset = 2*(high-low)/(low+2*center+high)
    predicted = last[:, k] * np.exp(2j*np.pi*offset)
    common = np.vdot(predicted, spectrum[:, first, k]).real
    if common < .5*np.sqrt(peak*power[first, k]) or power[first, k] < .5*power[first, k-1:k+2].max():
        return None
    previous = np.r_[reference.sum(), levels[:-1]]
    stops = np.flatnonzero((levels < peak*1e-5) | (levels > 2*previous))
    length = int(stops[0]) if stops.size else len(levels)
    if length < 2:
        return None
    if not overlap and not stops.size:
        similarity = np.sqrt(power[first:first+length]) @ np.sqrt(reference)
        affinity = similarity / np.sqrt(reference.sum()*power[first:first+length].sum(axis=1) + 1e-20)
        if np.min(affinity) > .995:
            return rest.copy()
    # 尾音和新声部同时出现时只转交匹配的频带，避免把整段都塞给同一把琴。
    moved = np.zeros_like(rest)
    if stops.size:
        spectrum[:, first+length:] = 0
    _add_frames(moved, spectrum*bands, 0, window, hop)
    if overlap:
        moved[:, :overlap] *= np.linspace(0., 1., overlap, dtype='f')
    return moved


def _continue_phrases(tracks, remainder, candidates, sr, projected):
    """补回筛选窗边缘遗失的起音和衰减。多个同组声部同时中断时不猜归属。"""
    step = round(.05*sr)
    window_size = 4*round(512*sr/44100)

    def active(x):
        levels = np.maximum.reduceat(np.abs(x), np.arange(0, x.shape[1], step), axis=1).max(axis=0)
        return levels > max(1e-7, levels.max() * 1e-5)

    # 用原始筛选窗定位断点。重叠相加后，窗边的少量能量会让断点晚一帧。
    missing = {k: ~active(x) for k, x in candidates.items()}
    available = active(remainder)
    for key, gaps in missing.items():
        edges = np.flatnonzero(np.diff(np.r_[False, gaps, False]))
        for a, b in edges.reshape(-1, 2):
            if not available[a:b].any():
                continue
            # 向前最多接回一个筛选窗，向后保留较长的自然衰减。
            for start, direction, limit in ((a, 1, 12), (b, -1, 4)):
                if not 0 < start < len(gaps):
                    continue
                if any(m[start] != m[start-1] for k, m in missing.items() if k != key):
                    continue
                stop = start + direction*min(b-a, limit)
                i = start - 1 if direction == 1 else start
                anchor = candidates[key][:, i*step:(i+1)*step][:, ::direction]
                if anchor.shape[1] < window_size:
                    continue
                # 频谱分配已在切点前开始淡出，提前一个窗接回，避免单采样跳变。
                overlap = window_size if projected else 0
                gap = slice(*sorted((start*step - direction*overlap, stop*step)))
                moved = _release(anchor, remainder[:, gap][:, ::direction], sr, overlap)
                if moved is not None:
                    if b-a > limit:
                        # 达到跟踪上限后平滑交还余量，避免在持续音的波峰截断。
                        edge = round(.015*sr)
                        moved[:, -edge:] *= np.linspace(1., 0., edge, dtype='f')
                    tracks[key][:, gap] += moved[:, ::direction]
                    remainder[:, gap] -= moved[:, ::direction]


def _complementary(parent, candidates, remainder, sr):
    """逐声道比较频带，避免不同音高或左右声道的过量与欠量互相抵消。"""
    size = round(.1*sr)
    for start in range(0, parent.shape[1], 32*size):
        def spectrum(x):
            block = x[:, start:start+32*size]
            if block.shape[1] % size:
                block = np.pad(block, ((0, 0), (0, -block.shape[1] % size)))
            # 这里只作保守的直通判定，不加窗，以免略过筛选边界的短淡化。
            return np.fft.rfft(block.reshape(2, -1, size))

        source, rest = spectrum(parent), spectrum(remainder)
        for audio in candidates.values():
            x = spectrum(audio)
            excess = np.maximum(0., ((x-source)*x.conj()).real)
            shared = np.abs(rest)*np.abs(x)
            if np.any((excess+shared).sum(axis=2) > .001*(np.abs(x)**2).sum(axis=2)+1e-10):
                return False
    return True


def partition_stem(parent, candidates, sr, *, sustain, unmasked=None):
    """分配同一基础组的录音。已互补的候选保留原相位，过量或重叠时再分配。"""
    # 若初筛只是在局部静音、淡入，用原始候选判断能否直通。淡入处与余量必然
    # 同源，不能因几毫秒的交接而重算整曲的频谱，尤其是补零的首尾。
    guides = unmasked if unmasked is not None else candidates
    remainder = parent.copy()
    for audio in guides.values():
        if audio.shape != parent.shape or not np.isfinite(audio).all():
            raise ValueError('细分乐器长度或数据异常。')
        remainder -= audio

    projected = not _complementary(parent, guides, remainder, sr)
    if projected:
        tracks = _project_group(parent, candidates, sr)
    else:
        tracks = {k: v.copy() for k, v in candidates.items()} if sustain else dict(candidates)
    if projected or guides is not candidates:
        remainder[:] = parent
        for audio in tracks.values():
            remainder -= audio
    if sustain and np.max(np.abs(remainder)) > 1e-6:
        _continue_phrases(tracks, remainder, candidates, sr, projected)
    return tracks, remainder


def _vocal_echo(lead, harmony, sr):
    """短延迟已由音色筛选复核。再查错开后仍高度一致的唱句回声。"""
    size = round(2*sr)
    radius = min(round(.4*sr), lead.shape[1]-1)
    nfft = 1 << (size + 2*radius - 1).bit_length()
    cross = np.zeros((2, 2, nfft//2+1), dtype=np.complex128)
    # 第二轨前后留出延迟范围。分批累加互谱，长曲无需对整段录音做 FFT。
    for start in range(0, lead.shape[1], size):
        x = lead[:, start:start+size]
        y = harmony[:, max(0, start-radius):start+size+radius]
        if start == 0:
            y = np.pad(y, ((0, 0), (radius, 0)))
        cross += np.fft.rfft(x, nfft).conj()[:, None, :] * np.fft.rfft(y, nfft)[None, :, :]
    # 两个声道直接相加会漏掉偏向一侧或反相的回声。对每个延迟的 2×2
    # 互相关矩阵求奇异值之和，得到声像旋转或翻转后能匹配的最大内积。
    (ll, lr), (rl, rr) = np.fft.irfft(cross)[..., :2*radius+1]
    correlation = np.sqrt(ll*ll + lr*lr + rl*rl + rr*rr + 2*np.abs(ll*rr - lr*rl))
    lag = int(correlation.argmax()) - radius
    a = lead[:, max(0, -lag):lead.shape[1]-max(0, lag)]
    b = harmony[:, max(0, lag):harmony.shape[1]-max(0, -lag)]
    # 按对齐后的短窗累加相关上界。没有回声的独唱区间不应稀释短句的相关度。
    step = round(.05*sr)
    bound = np.sqrt(_frame_dot(a, a, step) * _frame_dot(b, b, step)).sum()
    return correlation[lag+radius] > .9*max(bound, 1e-12)


def split_vocals(vocals, estimates, sr=44100, *, instruments=None):
    """只在总人声中能确认两条同时演唱的声部时细分。空结果表示保留总人声。"""
    if not np.isfinite(sr) or sr < 1000:
        raise ValueError('人声分析采样率无效。')
    x = np.asarray(vocals, dtype=np.float32)
    singers = {k: np.asarray(estimates[k], dtype=np.float32)
               for k in ('lead-vocal', 'back-vocal') if estimates and k in estimates}
    for audio in (x, *singers.values()):
        if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape != x.shape:
            raise ValueError('人声与候选须为等长双声道录音。')
        if not np.isfinite(audio.min(initial=0)) or not np.isfinite(audio.max(initial=0)):
            raise ValueError('人声或候选含无效采样。')
    if len(singers) < 2 or not x.shape[1]:
        return {}

    # 和声头可能把漏入 06 的旋律当成第二位歌手，用校正后的 01–05 排除同源片段。
    selected = select(singers, {**(instruments or {}), 'vocals': x}, sr)
    if len(selected) < 2 or _vocal_echo(selected['lead-vocal'], selected['back-vocal'], sr):
        return {}
    tracks, rest = partition_stem(x, selected, sr, sustain=False, unmasked=singers)
    # 分配后再核对独立频谱。只看整曲音色差异会把一位歌手交替的唱句拆成两轨，
    # 按整曲占比又会漏掉短暂的和声。要求可区分的同唱累计至少 0.3 秒。
    evidence = family_evidence(tracks, sr)
    if (not all(item['independent'] for item in evidence.values())
            or not any(item.get('distinctSeconds', 0) >= .3 for item in evidence.values())):
        return {}
    if max(rest.max(), -rest.min()) > 1e-6:
        tracks['vocal-remainder'] = rest
    else:
        # 只剩舍入误差，不另建一条近乎静音的录音，也不原地修改候选。
        tracks['lead-vocal'] = np.subtract(x, tracks['back-vocal'], out=rest)
    return tracks


def _corrections(spectra, voice, guide, band, melodic, context):
    """两个模型都支持的演唱才衰减。左右声道使用同一个增益。"""
    eps = 1e-10
    power = {k: _energy(x) for k, x in spectra.items()}
    mix = sum(spectra.values())
    total = _energy(mix)
    protected = sum(weight * power[k] for k, weight in
                    (('bass', 10), ('drums', 6), ('synth', 12)) if k in power)
    tones = sum(power[k] for k in melodic)
    confidence = support = shared = 0.
    v = _energy(voice)
    possible_voice = v

    def overlap(p, q):
        # 频格内的局部相关可能只是旁瓣。整帧也要有共同频谱，曲首尾用最近的
        # 完整帧复核，避免补零造成宽带泄漏而削掉无关乐器的起音。
        affinity = np.sqrt(p*q).sum(axis=1) / np.sqrt(p.sum(axis=1)*q.sum(axis=1) + eps)
        return _ramp(np.minimum(affinity, affinity[context]), .01, .03)[:, None]

    if guide is not None:
        g = _energy(guide)
        possible_voice = np.maximum(v, g)
        joint = np.sqrt(v*g)
        # 相位和能量同时吻合。某一模型把乐器误当作人声时，另一边可以否决。
        agreement = _ramp(_cross(voice, guide).real / (joint + eps), .08, .78)
        support = np.minimum(joint, 4 * np.minimum(v, g))
        active = _ramp(support.sum(axis=1) / (total.sum(axis=1) + eps), .001, .025)
        confidence = band * active[:, None] * agreement
        coherence = np.minimum(1., np.abs(_cross(mix, voice))**2 / (total*v + eps))
        shared = confidence * support / (support + total + 1.5*protected + 3*tones + eps)
        shared *= .6 + .4*coherence

    # 余量可能含乐器尾音。仅当一个声部明显占优且局部同相时才转交，
    # 其余声音继续单列。转交前后伴奏总和不变。
    remainder = spectra.get('remainder')
    if remainder is not None:
        r = power['remainder']
        strength = confidence * support / (support + .3*r + .025*protected + .13*tones + eps)
        strength = np.maximum(strength, shared) * overlap(r, v)
        residue = remainder[:, 2:-2, 1:-1]
        residual_change = -residue * strength
        # 只要有一路怀疑这里是人声，归回乐器就必须有更强的证据。
        competition = sum(power.values()) + possible_voice
        # 极弱的频格容易受窗函数旁瓣影响，不据此认领尾音。
        audible = _ramp(r / (r.max(axis=1, keepdims=True) + eps), 1e-6, 1e-5)
    for k in melodic:
        x, q = spectra[k], power[k]
        change = np.zeros_like(x[:, 2:-2, 1:-1])
        if guide is not None:
            match = np.abs(_cross(x, voice)) / np.sqrt(q*v + eps)
            # 加快退出乐器占优的频格，保住拨弦起音及钢琴延音。
            local = confidence * support**2 / (support**2 + (3.5*q + protected)**2 + eps)
            gain = np.maximum(.42*shared, local * _ramp(match, .38, .82))
            change -= x[:, 2:-2, 1:-1] * gain * overlap(q, v)
        if remainder is not None and not k.endswith('-remainder'):
            same = _cross(x, remainder).real / np.sqrt(q*r + eps)
            clear = _ramp(q / (competition + eps), .52, .85)
            portion = clear * audible * _ramp(same, .72, .94) * (1 - confidence) * overlap(q, r)
            moved = residue * portion
            change += moved
            residual_change -= moved
        yield k, change
    if remainder is not None:
        yield 'remainder', residual_change


def stem_corrections(tracks, voice, guide, melodic, sr=44100):
    """返回各录音的改变量。保护鼓、贝斯与独立的装饰音，避免整轨降音量。"""
    n = voice.shape[-1]
    if guide is not None and (guide.shape != voice.shape or not np.isfinite(guide).all()):
        raise ValueError('人声参照未正确对齐或包含无效采样。')
    if any(x.shape != voice.shape for x in tracks.values()):
        raise ValueError('声部长度或声道数不匹配。')
    keys = list(melodic)
    if 'remainder' in tracks:
        keys.append('remainder')
    if not keys or not n or (guide is None and (not melodic or 'remainder' not in tracks)):
        return {}
    hop = max(8, round(512*sr/44100))
    size = 4*hop
    window = np.hanning(size+1)[:-1].astype('f')
    hz = np.fft.rfftfreq(size, 1/sr)[1:-1].astype('f')
    band = _ramp(hz, 115, 240) * _ramp(-hz, -10800, -7600)
    frames = (n+hop-1)//hop + 3
    updates = {k: np.zeros(voice.shape, dtype='f') for k in keys}
    start = 0
    while start < frames:
        # 合并不足一个完整分析窗的末批，保证曲尾也能用完整帧核对。
        count = frames-start if frames-start < 136 else 128

        def fft(x):
            return _spectrum(x, (start-5)*hop, (start+count+2)*hop, window, hop)

        spectra = {k: fft(x) for k, x in tracks.items()}
        g = fft(guide) if guide is not None else None
        context = np.arange(count)
        if n >= 8*hop:
            context = np.clip(context, max(0, 5-start), min(count-1, n//hop-3-start))
        for k, change in _corrections(spectra, fft(voice), g, band, melodic, context):
            padded = np.pad(change, ((0, 0), (0, 0), (1, 1)))
            _add_frames(updates[k], padded, start, window, hop)
        start += count
    return updates
