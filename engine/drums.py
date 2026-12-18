"""Approximate drum submixes for listening, not isolated session tracks."""

import numpy as np


KIT_LABELS = {"kick": "底鼓", "snare": "军鼓", "toms": "通鼓", "hats": "踩镲",
              "percussion": "其他打击乐"}

# 旧版转谱和 MIDI 继续使用三组及其原有音高映射。
GUIDE_GROUPS = {"kick": "kick", "snare": "snare", "hats": "hats",
                "toms": "snare", "congas": "snare", "tambourine": "hats"}


def _power(audio, sr):
    n = audio.shape[1]
    spectrum = np.fft.rfft(audio * np.hanning(n))
    return np.fft.rfftfreq(n, 1 / sr), np.sum(np.abs(spectrum) ** 2, axis=0)


def drum_pitch(key, default, audio, sr, guide):
    """Check the recorded hit before assigning a more specific GM drum."""
    if sr < 2 * 60 or audio.shape[1] < .035 * sr:
        return default
    if key == "hats":
        if guide == "tambourine":
            hz, power = _power(audio[:, :round(.08 * sr)], sr)
            if power[hz > 2500].sum() > .35 * power.sum():
                return 54
        # A long low-frequency ring in the cymbal stem is not an open hat.
        if audio.shape[1] >= .14 * sr:
            hz, power = _power(audio[:, round(.07 * sr):round(.14 * sr)], sr)
            if power[hz > 4000].sum() > .55 * power.sum():
                return 46
    if guide in ("toms", "congas"):
        hz, power = _power(audio[:, :round(.10 * sr)], sr)
        body = int(np.argmax(power))
        if power[max(0, body-1):body+2].sum() < .25 * power.sum():
            return default
        if guide == "toms" and 60 <= hz[body] <= 320:
            return 41 if hz[body] < 105 else 45 if hz[body] < 160 else 48
        if guide == "congas" and 110 <= hz[body] <= 420:
            return 64 if hz[body] < 200 else 63
    return default


def _activity(magnitude, frequencies):
    """Combine sustained energy and recent attacks in a few broad bands."""
    flux = np.maximum(magnitude - np.roll(magnitude, 2, axis=0), 0)
    flux[:2] = 0

    def band(low, high):
        a, b = np.searchsorted(frequencies, [low, high])
        level = np.linalg.norm(magnitude[:, a:b], axis=1)
        attack = np.linalg.norm(flux[:, a:b], axis=1)
        # Keep the initial click with the following body of the hit.
        envelope = np.convolve(attack, [0.2, 0.65, 1, 0.82, 0.58, 0.32, 0.15], "same")
        return level + 0.5 * envelope

    low = band(25, 130)
    body = band(150, 400)
    rattle = band(450, 4000)
    treble = band(6200, 17500)
    air = band(9900, 18000)
    kick = np.maximum(low - 0.16 * body, 0.03 * low)
    snare = np.maximum(0.8 * body - 0.11 * low, 0) + rattle
    # Upper treble still signals a cymbal when a loud snare fires with it.
    hats = np.maximum(0.55 * treble + 0.75 * air - 0.45 * snare, 0.05 * treble)
    return [v[:, None].astype(np.float32) for v in (kick, snare, hats)]


def _spectrum(audio, left, right, window, hop):
    block = audio[:, max(0, left):min(audio.shape[1], right)]
    if not np.isfinite(block).all():
        raise ValueError("drum audio and estimates must be finite")
    block = np.pad(block, ((0, 0), (max(0, -left), max(0, right - audio.shape[1]))))
    slices = np.lib.stride_tricks.sliding_window_view(block, len(window), axis=1)[:, ::hop]
    return np.fft.rfft(slices * window, axis=-1)


def _smooth(a):
    # 相邻频格和前后两帧共同判断，避免零散的频谱空洞。
    f = .5*a[:, 1:-1] + .25*(a[:, :-2] + a[:, 2:])
    return .375*f[2:-2] + .25*(f[1:-3] + f[3:-1]) + .0625*(f[:-4] + f[4:])


def _add_frames(output, spectrum, start, window, hop):
    # 四倍重叠的周期 Hann 窗平方和为 1.5。
    time = np.fft.irfft(spectrum, n=4*hop, axis=-1) * (window/1.5)
    for quarter in range(4):
        offset = (start-3+quarter)*hop
        chunk = time[:, :, quarter*hop:(quarter+1)*hop].reshape(2, -1)
        left, right = max(0, offset), min(output.shape[1], offset+chunk.shape[1])
        if right > left:
            output[:, left:right] += chunk[:, left-offset:right-offset]


# 只用主体频带核对鼓件身份。确认后保留其他频带的鼓槌、响弦和余音。
_BODY = {"kick": (20, 155), "snare": (130, 4600),
         "toms": (50, 440), "hats": (3400, 22050)}
# 每步约 12 ms。前看四帧以保留鼓槌声，向后衰减约 190 ms 以跟随鼓皮共振。
_PAST, _AHEAD = 16, 4
_ENVELOPE = np.r_[np.hanning(2*_AHEAD+3)[1:_AHEAD+2],
                  np.exp(-np.arange(1, _PAST+1)/8)].astype("f")


def _kit_masks(drum, estimates, hz):
    """在完整鼓组内竞争分配。比对起音和衰减，避免弱副本另占一轨。"""
    energy = _smooth(np.sum(np.abs(drum)**2, axis=0))
    level = energy.sum(axis=1, keepdims=True)
    central = slice(_PAST, -_AHEAD)

    def local(values):
        return np.convolve(values.ravel(), _ENVELOPE, "valid")[:, None]

    shares, levels = {}, {}
    for key, guide in estimates:
        cross = _smooth((guide * drum.conj()).real.sum(axis=0))
        power = _smooth(np.sum(np.abs(guide)**2, axis=0))
        # 只有在原鼓组中同相的成分才可认领。限制偶然相交或反相的候选。
        aligned = cross / np.sqrt(energy * power + 1e-20)
        share = np.clip(cross / (energy + 1e-15), 0., 1.) * np.clip(aligned / .7, 0., 1.)
        # 康加鼓和铃鼓保护自己的声音。宽泛的 percussion 仅随未分配部分输出。
        if key not in _BODY:
            shares["percussion"] = np.maximum(shares.get("percussion", 0.), share)
            continue

        # 先排除明显不符的引导，例如只含底鼓低频的踩镲。通鼓最易重复
        # 拾取其他鼓皮声，对其主体能量相对完整鼓组的要求更高。
        a, b = np.searchsorted(hz, _BODY[key])
        explained = energy * share**2
        total = explained.sum(axis=1, keepdims=True)
        levels[key] = local(total)
        floor = .16 if key == "toms" else 0.
        body = explained[:, a:b].sum(axis=1, keepdims=True) / (total + floor*level + 1e-12)
        shares[key] = share * np.clip((body - .035) / .15, 0., 1.)

    weights = {}
    for key, share in shares.items():
        if key == "percussion":
            weights[key] = share[central]**4
            continue
        a, b = np.searchsorted(hz, _BODY[key])
        body = share[:, a:b]
        rival = np.zeros_like(body)
        for name, other in shares.items():
            if name != key:
                np.maximum(rival, other[:, a:b], out=rival)
        # 同一记军鼓的鼓皮也常出现在通鼓候选中。需要有这个鼓件自己占优的频谱。
        unique = energy[:, a:b] * body**2 * np.clip((body - rival) / .3, 0., 1.)
        support = local(unique.sum(axis=1)) / (levels[key] + 1e-12)
        confidence = np.clip((support - .04) / .22, 0., 1.)
        strength = share[central]
        if key == "hats":
            # 响弦或铃鼓同时发声时，只加强有独立踩镲证据的高频。
            strength = np.minimum(1., strength * (1. + .65*np.clip((hz-2500)/4000, 0., 1.)))
        weights[key] = strength**4 * confidence

    # 对没有明确归属的频格保留余量。多个鼓件同拍时，分配比例之和不超过一。
    total = sum(weights.values())
    unknown = np.maximum(0., .85 - np.maximum.reduce(list(weights.values()))**.25)**4
    return {k: v / (total + unknown) for k, v in weights.items() if k != "percussion"}


def _protect_ring(rest, output, guide, sr):
    """强击会在数帧内遮住弱共振。只在前后同相且仍在衰减的短缺口复核。"""
    size = round(.02*sr)
    if size < 8 or output.shape[1] < 3*size:
        return

    def frames(y):
        return y[:, :y.shape[1]//size*size].reshape(2, -1, size)

    def dot(a, b):
        return np.einsum("ijk,ijk->j", a, b, dtype=np.float64)

    remaining, target, basis = frames(rest), frames(output), frames(guide)
    power = dot(basis, basis)
    match = dot(target, basis)
    good = (power > 1e-9) & (match > .98*np.sqrt(power*dot(target, target)))
    anchors = np.flatnonzero(good)
    gaps = np.diff(anchors)
    window = np.hanning(size)
    for i in np.flatnonzero((gaps > 1) & (gaps <= 7)):
        left, right = anchors[i:i+2]
        span = slice(left, right+1)
        levels = power[span]
        if (levels[-1] >= levels[0] or np.any(levels[1:] > 1.35*levels[:-1])
                or np.any(levels[1:] < .2*levels[:-1])):
            continue
        # 从本轨与未分配的鼓声逐帧求投影，其他已确认的鼓件不参与。
        # 短暂的宽带起音会产生离群值，中间的大多数帧和两侧都要支持同一增益。
        ref = basis[:, span]
        source = remaining[:, span] + target[:, span]
        weighted = ref * window**2
        ratios = dot(source, weighted) / (dot(ref, weighted) + 1e-15)
        scale = np.median(ratios)
        if (not .15 <= scale <= 1. or np.any(dot(source, source) < .25*scale**2*levels)
                or np.any(np.abs(match[[left, right]] / levels[[0, -1]] - scale) > .1*scale)
                or np.count_nonzero(np.abs(ratios[1:-1] - scale) <= .15*scale) <= (right-left-1)/2):
            continue
        # 短窗里的低音不足整周期，直流格随相位变化，不用它判断音色。
        spectrum = np.abs(np.fft.rfft(ref * window)).sum(axis=0)[:, 1:]
        spectrum /= np.linalg.norm(spectrum, axis=1, keepdims=True) + 1e-15
        if np.min(spectrum @ spectrum[0]) < .95:
            continue
        section = slice(left*size, (right+1)*size)
        blend = np.ones((right+1-left)*size, dtype="f")
        blend[:size] = np.linspace(0., 1., size)
        blend[-size:] = blend[:size][::-1]
        delta = (scale*ref.reshape(2, -1) - output[:, section])*blend
        output[:, section] += delta
        rest[:, section] -= delta


def split_kit(audio, sr=44100, *, estimates=None):
    """从鼓组录音估计可独听的鼓件。空结果表示保留完整鼓组。"""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2 or not np.isfinite(sr) or sr <= 0:
        raise ValueError("鼓组需要双声道录音和有效采样率。")
    n = x.shape[1]
    guides = {}
    for key, estimate in (estimates or {}).items():
        if key not in _BODY and key not in ("congas", "tambourine"):
            continue
        guide = np.asarray(estimate, dtype=np.float32)
        if guide.shape != x.shape:
            raise ValueError(f"{key} 与鼓组录音不对齐。")
        guides[key] = guide
    if not n or guides.keys().isdisjoint(_BODY):
        return {}
    outputs = {k: np.zeros_like(x, order="C") for k in _BODY if k in guides}
    hop = max(8, round(512*sr/44100))
    window = np.hanning(4*hop+1)[:-1].astype("f")
    hz = np.fft.rfftfreq(4*hop, 1/sr)[1:-1].astype("f")
    frames = (n+hop-1)//hop + 3
    # 除起音与尾音的上下文，频谱平滑还需前后各两帧。只合成中央部分。
    before, after = _PAST+2, _AHEAD+2
    for start in range(0, frames, 128):
        count = min(128, frames-start)
        left, right = (start-3-before)*hop, (start+count+after)*hop
        drum = _spectrum(x, left, right, window, hop)
        spectra = ((k, _spectrum(y, left, right, window, hop)) for k, y in guides.items())
        for key, weight in _kit_masks(drum, spectra, hz).items():
            mask = np.pad(weight, ((0, 0), (1, 1)), mode="edge")
            _add_frames(outputs[key], drum[:, before:-after]*mask, start, window, hop)

    # 过滤微弱候选后再计算差量，未确认的敲击和混响都保留在其他打击乐中。
    def peak(y):
        return max(y.max(), -y.min())

    floor = max(1e-5, .025*peak(x))
    parts = {k: y for k, y in outputs.items() if peak(y) >= floor}
    if not parts:
        return {}
    rest = x.copy()
    for y in parts.values():
        rest -= y
    for key, y in parts.items():
        if key in ("kick", "toms"):
            _protect_ring(rest, y, guides[key], sr)
    if peak(rest) > 1e-6:
        parts["percussion"] = rest
    elif len(parts) > 1:
        # 只剩浮点舍入误差时，直接归回首轨，不另列一条近乎静音的录音。
        parts[next(iter(parts))] += rest
    return parts if len(parts) > 1 else {}


def split_drums(audio, sr=44100, *, estimates=None):
    """Return phase-aligned float32 kick, snare and hats estimates for stereo audio.

    Toms, cymbals and other percussion follow the most similar group. Identical
    soft masks on left and right preserve the stereo image. The three outputs
    sum to the input, including any bleed from the preceding drum separation.
    Optional aligned estimates guide the masks without adding outside audio.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError("audio must have shape (2, samples)")
    if sr <= 0:
        raise ValueError("sr must be positive")
    n = x.shape[1]
    guides = {}
    for key, estimate in (estimates or {}).items():
        if key not in GUIDE_GROUPS:
            continue
        guide = np.asarray(estimate, dtype=np.float32)
        if guide.shape != x.shape:
            raise ValueError(f"{key} estimate must be aligned with the drum track")
        guides[key] = guide
    kick = np.zeros_like(x, order="C")
    hats = np.zeros_like(kick)
    if not n or (not guides and not np.any(x)):
        return {"kick": kick, "snare": x.copy(), "hats": hats}

    size = 4 * max(8, round(512 * sr / 44100))
    hop = size // 4
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    f = np.fft.rfftfreq(size, 1 / sr).astype(np.float32)
    # Frequency priors let a kick retain its beater and a snare retain its
    # high-frequency wires when there is little evidence of simultaneous hats.
    low_pass = 1 / (1 + (f / 145) ** 6)
    high_pass = 1 - 1 / (1 + (f / 5350) ** 5)
    kick_shape = 1.9 * low_pass + 0.16 / (1 + (f / 350) ** 3) + 0.04 * (1 - high_pass)
    snare_shape = (1 - 0.96 * low_pass) * (1 - 0.57 * high_pass)
    hat_shape = 2.6 * high_pass + 0.018 * (1 - 1 / (1 + (f / 800) ** 4))

    # Analyze bounded batches with look-behind and look-ahead for the flux
    # envelope. Only the central frames contribute to overlap-add.
    frames = (n + hop - 1) // hop + 3
    context = 6
    for start in range(0, frames, 256):
        count = min(256, frames - start)
        left = (start - 3 - context) * hop
        right = (start + count + context) * hop
        spectrum = _spectrum(x, left, right, window, hop)
        magnitude = np.sqrt(np.sum(np.abs(spectrum) ** 2, axis=0))
        k, s, h = _activity(magnitude, f)
        central = slice(context, context + count)
        spectrum = spectrum[:, central]
        kw = k[central] * kick_shape
        hw = h[central] * hat_shape
        total = kw + hw + s[central] * snare_shape + 1e-30
        if guides:
            # Assign only the power explained by the model. Keep the original
            # frequency priors for any unclaimed bins or missing instruments.
            powers = {}
            for key, guide in guides.items():
                estimate = _spectrum(guide, left, right, window, hop)[:, central]
                group = GUIDE_GROUPS[key]
                powers[group] = powers.get(group, 0) + np.sum(np.abs(estimate) ** 2, axis=0)
            explained = sum(powers.values())
            residual = np.maximum(magnitude[central] ** 2 - explained, 0)
            kw = powers.get("kick", 0) + residual * (kw / total)
            hw = powers.get("hats", 0) + residual * (hw / total)
            total = explained + residual + 1e-30

        for weight, output in ((kw, kick), (hw, hats)):
            _add_frames(output, spectrum * (weight / total), start, window, hop)

    snare = np.subtract(x, kick)
    snare -= hats
    return {"kick": kick, "snare": snare, "hats": hats}
