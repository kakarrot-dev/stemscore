"""逐轨估计音符并写入 Type 1 MIDI。所有时间均以原始音频起点为零。

使用 Spotify AB 的 Basic Pitch 0.4.0 原版 nmp.onnx（Apache-2.0）。
https://github.com/spotify/basic-pitch
窗口拼接、音符解码、鼓组起音估算及 MIDI 写出由本模块实现。
"""
from bisect import bisect_right
import hashlib
import math
from pathlib import Path
import struct

import numpy as np

from drums import GUIDE_GROUPS, drum_pitch


MODEL = Path(__file__).resolve().parent / "model" / "nmp.onnx"
SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
PROGRAM = {"guitar": 24, "piano": 0, "bass": 33, "vocals": 53}
VOCALS = {"vocals", "lead-vocal", "back-vocal"}
PIANOS = {"piano", "digital-piano", "acoustic-piano"}
PLUCKED = {"guitar", "electric-guitar", "acoustic-guitar", "dobro", "banjo", "mandolin",
           "ukulele", "sitar", "harp", "harpsichord"}
BASSES = {"bass", "double-bass"}
PERCUSSION = {"kick": 36, "snare": 38, "hats": 42}
RATE, WINDOW, HOP = 22050, 43844, 256
# 两端各留约 0.17 秒上下文。用整数帧推进，避免窗口尾部的不足一帧累积成时间偏移。
MARGIN, STEP = 15, 142
OUTPUTS = ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"]
RESOLUTION = 960


def _load_model():
    import onnxruntime as ort

    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Basic Pitch 音符识别模型校验失败。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])


def _check_rate(sr):
    if not math.isfinite(sr) or sr <= 0:
        raise ValueError("采样率必须为正数。")


def _audio(parts, key):
    if key not in parts:
        return None
    x = np.asarray(parts[key], dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError(f"{key} 应为双声道音轨。")
    if x.size == 0:
        return None
    peak = np.maximum(x.max(), -x.min())
    if not np.isfinite(peak):
        raise ValueError(f"{key} 音轨含有无效采样。")
    return x if peak > 1e-6 else None


def _windows(x, sr, count):
    # 截取当前窗口后再混成单声道、低通降采样，限制长音频的额外内存占用。
    ratio = sr / RATE
    length = math.ceil(WINDOW * ratio)
    if sr > RATE:
        half = math.ceil(12 * ratio)
        kernel = np.sinc(np.arange(-half, half + 1) * (.9 / ratio)) * np.blackman(2 * half + 1)
        kernel = (kernel / kernel.sum()).astype(np.float32)
    if not ratio.is_integer():
        positions = np.arange(WINDOW) * ratio
        samples = np.arange(length)
    for frame in range(0, count, STEP):
        start = round((frame - MARGIN) * HOP * ratio)
        end = start + length
        chunk = x[:, max(start, 0):end]
        mono = chunk.mean(axis=0)
        if np.max(np.abs(mono)) < .05 * np.max(np.abs(chunk)):
            mono = chunk[0]  # 左右声道反相时避免丢失整段声音。
        mono = np.pad(mono, (max(-start, 0), max(end - x.shape[1], 0)))
        if sr > RATE:
            mono = np.convolve(mono, kernel, mode="same")
        if ratio.is_integer():
            mono = mono[::int(ratio)]
        else:
            mono = np.interp(positions, samples, mono).astype(np.float32)
        yield frame, mono


def _predict(session, x, sr):
    count = math.ceil(x.shape[1] * RATE / (sr * HOP))
    strength = np.zeros((88, count), dtype=np.float32)
    attacks = np.zeros_like(strength)
    # 轮廓每个半音有三个频格。只需保存其相对强度，避免长曲再常驻上百 MB。
    contours = np.zeros((count, 264), dtype=np.uint8)
    levels = np.empty(count, dtype=np.float32)
    for frame, mono in _windows(x, sr, count):
        length = min(STEP, count - frame)
        dst = slice(frame, frame + length)
        center = mono[MARGIN * HOP:(MARGIN + length) * HOP].reshape(length, HOP)
        levels[dst] = np.max(np.abs(center), axis=1)
        if levels[dst].max() <= 1e-6:
            continue
        note, onset, contour = session.run(OUTPUTS, {"serving_default_input_2:0": mono[None, :, None]})
        strength[:, dst] = note[0, MARGIN:MARGIN + length].T
        attacks[:, dst] = onset[0, MARGIN:MARGIN + length].T
        contours[dst] = np.rint(contour[0, MARGIN:MARGIN + length] * 255)
    # 模型逐窗归一化。按整轨电平排除被放大的残响、静音和极弱串音。
    strength[:, levels < max(1e-6, levels.max() * .003)] = 0
    return strength, attacks, levels, contours


def _band_level(x, sr, a, b, pitch):
    """用基频附近的谱峰估算逐音电平，左右声道分别求谱，避免反相抵消。"""
    start, end = (round(frame * HOP * sr / RATE) for frame in (a, b))
    chunk = x[:, start:end]
    if chunk.shape[1] < 4:
        return 0.
    window = np.hanning(chunk.shape[1])
    size = 1 << (2 * chunk.shape[1] - 1).bit_length()
    center = 440 * 2 ** ((pitch - 69) / 12) * size / sr
    width = max(.5, center * .03)
    lo, hi = max(1, math.ceil(center - width)), math.floor(center + width) + 1
    band = np.fft.rfft(chunk * window, n=size)[:, lo:hi]
    return float(np.linalg.norm(band, axis=0).max(initial=0) * math.sqrt(2) / window.sum())


def _candidates(strength, attacks, levels, contours, vocal, *, key=None, audio=None, sr=RATE):
    notes = []
    reference = max(float(levels.max()), 1e-6)
    struck = key in PIANOS or key in PLUCKED
    bass = key in BASSES
    minimum = 4 if struck else 5 if bass else 6
    for pitch, (values, onset) in enumerate(zip(strength, attacks), 21):
        active = np.flatnonzero(values >= .3)
        if not active.size:
            continue
        # 容许约 45 ms 的短暂掉音，持续音内出现新的起音峰时才拆开同音连弹。
        breaks = np.flatnonzero(np.diff(active) > 5)
        starts = np.r_[active[0], active[breaks + 1]]
        ends = np.r_[active[breaks] + 1, active[-1] + 1]
        peaks = np.flatnonzero((onset[1:-1] >= .55) & (onset[1:-1] > onset[:-2])
                               & (onset[1:-1] >= onset[2:])) + 1
        for start, end in zip(starts, ends):
            if end - start < minimum:
                continue
            cuts = [int(start)]
            for attack in peaks[np.searchsorted(peaks, start):np.searchsorted(peaks, end)]:
                if attack - start < min(5, minimum) and end - attack >= minimum:
                    cuts[0] = int(attack)
                elif attack - cuts[-1] >= minimum and end - attack >= minimum:
                    # 分离后的渐强起音可能产生第二个起音峰。音高置信度仍在
                    # 持续爬升时按一次起音处理，保留下方的预回声修正。
                    if (struck or bass) and attack - cuts[-1] <= 10:
                        rise = values[cuts[-1]:attack+1]
                        if rise[-1] > rise[0] + .14 and np.diff(rise).min() >= -.01:
                            continue
                    # 吐字可能只有弱起音峰，要求同时有电平回升，避免把持续颤音反复切开。
                    articulated = vocal and levels[attack-4:attack].min() < .75 * levels[attack:attack+5].max()
                    valley = values[attack-4:attack].min()
                    # 钢琴复击、拨弦或贝斯再拨时，旧音常未消失。只检查该键的
                    # 能量是否重新上升，避免和弦里别的声部起音带动持续音。
                    if (struck or bass) and audio is not None:
                        before = _band_level(audio, sr, max(cuts[-1], attack-5), attack, pitch)
                        after = _band_level(audio, sr, attack, min(end, attack+5), pitch)
                        articulated = after > max(1.55 * before, .01 * reference)
                    if (not articulated and valley > .62
                            and attacks[:, attack-1:attack+2].max() > onset[attack] + .05):
                        continue
                    if onset[attack] >= .78 or valley < .45 or articulated:
                        cuts.append(int(attack))
            cuts.append(int(end))
            for a, b in zip(cuts, cuts[1:]):
                confidence = values[a:b]
                index = pitch - 21
                attack_peak = onset[max(0, a-2):a+5].max()
                peak = confidence.max()
                # 短促拨弦、断奏的帧置信度常比长音低。要求同时有清楚的
                # 起音与连续轮廓，低音区还要排除邻近半音中较弱的估计。
                if b - a < 6 or peak < .45:
                    if not ((struck and attack_peak >= .76 and peak >= .33)
                            or (bass and attack_peak >= .50 and peak >= .35)):
                        continue
                    contour = contours[a:b, 3*index:3*index+3].max(axis=1)
                    if np.count_nonzero(contour >= .21 * 255) < 3:
                        continue
                    if bass and peak < strength[max(0, index-2):index+3, a:b].max():
                        continue
                elif peak < .68 and attack_peak < .46:
                    continue
                # 二到四次谐波可能误报为独立音。仅在它们比基音弱、且缺少
                # 独立的轮廓峰时剔除，避免把有清楚谱峰的八度叠奏一并抹掉。
                mean = float(confidence.mean())
                if any(index >= gap and mean < .72 * strength[index-gap, a:b].mean()
                       for gap in (12, 19, 24)):
                    contour = contours[a:b, 3*index:3*index+3].max(axis=1)
                    if contour.mean() < .42 * 255:
                        continue
                local = levels[a:min(a + (12 if bass else 9), b)]
                # 分离模型有时在突发音之前产生极弱的预回声。
                a += int(np.argmax(local >= .03 * local.max()))
                volume = float(local.max())
                if audio is not None:
                    # 基频较弱的乐器保留少量宽频电平，避免真实音符完全消失。
                    volume = max(.06 * volume, _band_level(audio, sr, a, min(a + len(local), b), pitch))
                notes.append([a, b, pitch, volume])
    if audio is not None and notes:
        reference = max(1e-6, max(n[3] for n in notes))
    for note in notes:
        note[3] = max(1, round(120 * math.sqrt(note[3] / reference)))
    return sorted(notes)


def _join_slides(candidates, attacks, contours):
    """同一条连续轮廓有时会触发相邻半音。保留有两个独立峰的双音和清晰的新起音。"""
    notes, active = [], []
    for note in candidates:
        a, b, pitch, _ = note
        active = [(old, tail) for old, tail in active if old[1] > a]
        for i, (old, tail) in enumerate(active):
            overlap = min(old[1], b) - a
            if abs(old[2] - pitch) > 2 or abs(tail - pitch) != 1 or overlap < 4:
                continue
            if attacks[pitch - 21, max(0, a-2):a+4].max() >= .8:
                continue
            low = (min(tail, pitch) - 21) * 3 + 1
            band = contours[a:a+overlap, low-1:low+5]
            # 相邻两个半音中心之间若持续有波谷，则有两条独立的音高线。
            both = np.minimum(band[:, 1], band[:, 4])
            valley = np.minimum(band[:, 2], band[:, 3])
            if np.mean((both > .28 * 255) & (valley < .8 * both)) >= .2:
                continue
            if np.mean(band.max(axis=1) > .31 * 255) < .7:
                continue
            if b > old[1]:
                old[1] = b
                active[i] = old, pitch
            break
        else:
            notes.append(note)
            active.append((note, pitch))
    # 滑到相邻音再回到原音时，合并后的尾音可能越过同键下一次起音。
    # 在提取弯音前截断，让解析文件、试听和 MIDI 使用相同的时值。
    previous = {}
    for note in notes:
        start, _, pitch, _ = note
        if pitch in previous:
            old = previous[pitch]
            old[1] = min(old[1], start)
        previous[pitch] = note
    return notes


def _bend(contours, a, b, pitch):
    """在音符附近插值轮廓峰，仅返回可信且持续变化的绝对时间、音分对。"""
    if b - a < 12:
        return []
    center = (pitch - 21) * 3 + 1
    lo = max(1, center - 6)
    hi = min(contours.shape[1] - 1, center + 7)
    frames = np.arange(a + 2, b - 2)
    peaks = contours[a+2:b-2, lo:hi].argmax(axis=1) + lo
    top = contours[frames, peaks].astype(float)
    valid = np.flatnonzero(top >= .31 * 255)
    if len(valid) < .7 * len(frames) or np.max(np.diff(valid)) > 7:
        return []
    left = contours[frames, peaks - 1].astype(float)
    right = contours[frames, peaks + 1].astype(float)
    offset = np.clip(.5 * (right - left) / np.maximum(2 * top - left - right, 1), -.5, .5)
    cents = np.interp(frames, frames[valid], (peaks[valid] + offset[valid] - center) * (100 / 3))
    # 中值滤波抑制零星跳格，保留连续颤音。稳定的调音偏差不写为滑音。
    cents = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(cents, 2, 'edge'), 5), axis=1)
    if np.ptp(np.percentile(cents, [5, 95])) < 28 or np.max(np.abs(np.diff(cents))) > 55:
        return []
    curve = []
    for frame, value in zip(frames, np.rint(cents).clip(-200, 200).astype(int)):
        if not curve or abs(value - curve[-1][1]) >= 4:
            time = a if not curve else int(frame)
            curve.append([round(time * HOP / RATE, 5), int(value)])
    return curve


def _decode(strength, attacks, levels, contours, duration, key, audio=None, sr=RATE):
    candidates = _candidates(strength, attacks, levels, contours, key in VOCALS,
                             key=key, audio=audio, sr=sr)
    if key not in PIANOS:
        candidates = _join_slides(candidates, attacks, contours)
    # 两半音内的复音会争用同一段轮廓，保留音符，跳过归属不明的弯音。
    active, ambiguous = [], set()
    for i, (a, b, pitch, _) in enumerate(candidates):
        active = [j for j in active if candidates[j][1] > a]
        for j in active:
            if abs(candidates[j][2] - pitch) <= 2 and min(b, candidates[j][1]) - a >= 4:
                ambiguous.update((i, j))
        active.append(i)
    notes, bends = [], []
    for i, (a, b, pitch, velocity) in enumerate(candidates):
        start = a * HOP / RATE
        stop = min(b * HOP / RATE, duration)
        notes.append([round(start, 5), round(stop - start, 5), pitch, velocity])
        if key in PIANOS or i in ambiguous:
            continue
        curve = _bend(contours, a, b, pitch)
        if curve:
            bends.append([round(start, 5), pitch, curve])
    return notes, bends


def transcribe_with_bends(parts, sr=44100):
    """逐轨估算非打击乐音符，弯音按 [起点秒数, 音高, [[绝对秒数, 音分], ...]] 返回。"""
    _check_rate(sr)
    result, bends = {}, {}
    session = None
    for key in parts:
        if key == "drums" or key in PERCUSSION:
            continue
        result[key] = []
        x = _audio(parts, key)
        if x is None:
            continue
        if session is None:
            session = _load_model()
        result[key], curves = _decode(*_predict(session, x, sr), x.shape[1] / sr, key, x, sr)
        if curves:
            bends[key] = curves
    return result, bends


def transcribe(parts, sr=44100):
    """返回四轨估算音符，每项为 [起点秒数, 时长秒数, MIDI 音高, 力度 1–127]。"""
    notes, _ = transcribe_with_bends({k: parts[k] for k in PROGRAM if k in parts}, sr)
    return {key: notes.get(key, []) for key in PROGRAM}


def _energy(x, hop):
    count = math.ceil(x.shape[1] / hop)
    energy = np.empty(count, dtype=np.float32)
    for frame in range(0, count, 1024):
        block = x[:, frame * hop:(frame + 1024) * hop]
        power = (block ** 2).mean(axis=0)
        power = np.pad(power, (0, -len(power) % hop))
        values = np.sqrt(power.reshape(-1, hop).mean(axis=1))
        energy[frame:frame + len(values)] = values
    return energy


def _hit_guide(guides, audio, start, hop):
    """比对同窗起音和与录音同相的分量。只在一个具体类别明显占优时细分。"""
    segment = slice(start * hop, (start + 4) * hop)
    previous = slice(max(0, start - 4) * hop, start * hop)
    hit = audio[:, segment]
    level = float(np.sum(hit ** 2))
    if not level:
        return None
    matches = []
    for key, estimate in guides.items():
        current = estimate[:, segment]
        if start and np.mean(current ** 2) < 1.8 * np.mean(estimate[:, previous] ** 2):
            continue
        share = float(np.sum(hit * current)) / level
        if share > .25:
            matches.append((share, key))
    if not matches:
        return None
    # 通用打击乐有时会和铃鼓等专用头重叠。专用头只解释了少部分
    # 瞬态时保留原分类，不让弱串音抢占整击。
    general = max((power for power, key in matches if key == "percussion"), default=0.)
    named = sorted((power, key) for power, key in matches if key != "percussion")
    if (named and named[-1][0] >= .9 * general
            and (len(named) == 1 or named[-1][0] > 1.4 * named[-2][0])):
        return named[-1][1]
    return "percussion"


def transcribe_drums(parts, sr=44100, *, estimates=None):
    """从三个试听子轨检测敲击。辅助估计仅用于复核录音内的起音与鼓类。"""
    _check_rate(sr)
    result = {key: [] for key in PERCUSSION}
    hop = max(1, round(.01 * sr))
    signals = {}
    envelopes = {}
    for key in PERCUSSION:
        x = _audio(parts, key)
        if x is not None:
            signals[key] = x
            envelopes[key] = _energy(x, hop)
    guides = {key: {} for key in envelopes}
    for name in (estimates or {}):
        if name not in GUIDE_GROUPS and name != "percussion":
            continue
        estimate = _audio(estimates, name)
        for key in guides:
            if name == "percussion" or GUIDE_GROUPS[name] == key:
                if np.shape(estimates[name]) != signals[key].shape:
                    raise ValueError(f"{name} 估计必须与鼓组录音对齐。")
                if estimate is not None:
                    guides[key][name] = estimate
    for key, energy in envelopes.items():
        # 用前 40 ms 的平均能量作基线，避免延音和尾响反复触发。
        padded = np.pad(energy, (4, 1))
        growth = energy - np.convolve(padded[:-2], [.25] * 4, mode="valid")
        peak = float(energy.max())
        hits = np.flatnonzero((growth > max(peak * .04, 1e-5)) & (growth > energy * .4)
                              & (energy > padded[3:-2]) & (energy >= padded[5:]))
        previous = -10
        previous_end = 0
        matched = []
        for i in hits:
            if i - previous < (5 if key == "kick" else 4):
                continue
            # 连击须有独立的衰减谷，避免把同一击的鼓腔振荡重复计数。
            if i - previous < 8 and energy[previous:i].min() > .48 * energy[i]:
                continue
            # 同一个瞬态可能在其他两轨留下较弱的串音。按相邻 50 ms 排除重复触发。
            nearby = slice(max(0, i - 2), i + 3)
            leakage = {"kick": .05, "snare": .14, "hats": .02}[key]
            if any(energy[i] < leakage * other[nearby].max(initial=0)
                   for name, other in envelopes.items() if name != key):
                continue
            start = int(i)
            while start > i - 3 and start > 0 and energy[start-1] > energy[i] * .19:
                # 上一击尚未衰减完时，回溯到新的陡升沿即可，避免抢占上一音的尾部。
                if start <= previous_end and energy[start-1] < .5 * energy[start]:
                    break
                start -= 1
            guide = _hit_guide(guides[key], signals[key], start, hop) if guides[key] else None
            if growth[i] < peak * .09 and not guide:
                continue
            # 军鼓鼓腔与底鼓高端重合。回到两轨合成的鼓声检查是否还有独立低频。
            snare_peak = envelopes["snare"][nearby].max(initial=0) if "snare" in envelopes else 0
            if key == "kick" and snare_peak > .4 * energy[i]:
                stop = min((start + 8) * hop, signals["kick"].shape[1], signals["snare"].shape[1])
                segment = slice(start * hop, stop)
                body = signals["kick"][:, segment] + signals["snare"][:, segment]
                if body.shape[1] >= 4 * hop:
                    power = (np.abs(np.fft.rfft(body * np.hanning(body.shape[1]))) ** 2).sum(axis=0)
                    hz = np.fft.rfftfreq(body.shape[1], 1 / sr)
                    low = (hz >= 25) & (hz < 115)
                    if power[low].sum() < .04 * power.sum():
                        continue
                    # 强军鼓的谱峰裙边也会越过频带边界，弱底鼓应有自己的低频峰。
                    if snare_peak > 2 * energy[i]:
                        peaks = (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
                        if not np.any(peaks & low[1:-1]):
                            continue
            # 底鼓的槌头声很短，若没有持续的鼓腔或响弦声，不重复触发军鼓。
            if (key == "snare" and "kick" in envelopes and i + 4 < len(energy)
                    and envelopes["kick"][nearby].max(initial=0) > 2 * energy[i]
                    and energy[i+1:i+5].mean() < .15 * energy[i]):
                continue
            # 软掩码可把衰减中的响弦逐渐转移到镲轨。用二阶差分检查合并后的
            # 高频能量是否真的出现新起音，保留军鼓上叠加的镲片。
            if key == "hats" and start >= 3 and snare_peak > 2 * energy[i]:
                stop = min((start + 3) * hop, signals["hats"].shape[1], signals["snare"].shape[1])
                segment = slice((start - 3) * hop, stop)
                sound = signals["hats"][:, segment] + signals["snare"][:, segment]
                if sound.shape[1] > 3 * hop + 2:
                    treble = _energy(np.diff(sound, n=2, axis=1), hop)
                    if treble[3:].max() < 1.15 * treble[:3].mean():
                        continue
            previous = i
            end = int(i) + 1
            limit = start + (60 if key == "hats" else 25)
            while end < min(len(energy), limit) and energy[end] > energy[i] * .18:
                end += 1
            a = round(start * hop / sr, 5)
            b = round(min(end * hop, signals[key].shape[1]) / sr, 5)
            if start < previous_end:
                last = result[key][-1]
                last[1] = round(a - last[0], 5)
            previous_end = end
            velocity = round(120 * math.sqrt(energy[i] / peak))
            result[key].append([a, round(b - a, 5), PERCUSSION[key], velocity])
            matched.append(guide)
        # 后续起音可能截短上一击，先确定实际尾长，再判开闭镲。
        for note, guide in zip(result[key], matched):
            a, length = note[:2]
            sound = signals[key][:, round(a * sr):round((a + length) * sr)]
            note[2] = drum_pitch(key, note[2], sound, sr, guide)
    return result


def _delta(ticks):
    data = bytearray([ticks & 127])
    while ticks > 127:
        ticks >>= 7
        data.insert(0, 128 | (ticks & 127))
    return data


def _track(events):
    data = bytearray()
    last = 0
    for tick, _, message in sorted(events):
        data += _delta(tick - last) + message
        last = tick
    data += b"\x00\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data


def _tempo_track(bpm, tempo_map, *, meter=None, cues=None, shift=0):
    """按写出的整数 tick 和整数微秒还原各段起点，避免变速点取整误差逐段累积。"""
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("BPM 必须为正数。")
    times, ticks, rates, events = [], [], [], []
    previous = None
    for start, speed in tempo_map or [(0, bpm)]:
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("速度图的 BPM 必须为正数。")
        tempo = round(60_000_000 / speed)
        if not 1 <= tempo <= 0xFFFFFF:
            raise ValueError("BPM 超出 MIDI 表示范围。")
        if not math.isfinite(start) or (not ticks and start != 0):
            raise ValueError("速度图必须从第 0 秒开始。")
        if ticks:
            delta = round((start - times[-1]) * rates[-1])
            if start <= previous or delta <= 0:
                raise ValueError("变速点必须递增且至少间隔一个 tick。")
            ticks.append(ticks[-1] + delta)
            times.append(times[-1] + delta / rates[-1])
        else:
            ticks.append(0)
            times.append(0.)
        rates.append(RESOLUTION * 1_000_000 / tempo)
        when = ticks[-1] + shift if ticks[-1] else 0
        events.append((when, 0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")))
        previous = start

    def tick(seconds):
        i = bisect_right(times, seconds) - 1
        return shift + ticks[i] + round((seconds - times[i]) * rates[i])

    if meter:
        num, den = meter
        if not 1 <= num <= 255 or den not in (1, 2, 4, 8, 16, 32):
            raise ValueError("无效拍号。")
        events.append((0, 1, bytes([255, 88, 4, num, den.bit_length() - 1, 24, 8])))
    for start, label in cues or []:
        if not math.isfinite(start) or start < 0:
            raise ValueError("无效段落起点。")
        name = label.encode("utf-8")
        events.append((tick(start), 2, b"\xff\x06" + _delta(len(name)) + name))

    return _track(events), tick


def bar_alignment(bpm, tempo_map, meter, downbeat):
    """整体前置静音至首个可靠重拍落在小节线上，变速点随同音符一起移动。"""
    _, tick = _tempo_track(bpm, tempo_map, meter=meter)
    bar = RESOLUTION * 4 * meter[0] // meter[1]
    shift = -tick(downbeat) % bar
    initial = tempo_map[0][1] if tempo_map else bpm
    return shift, shift * round(60_000_000 / initial) / (1_000_000 * RESOLUTION)


def _timed_notes(key, notes, tick):
    # 同键重复时，先截断上一音的尾部。同一 tick 内总是先关旧音，再开新音。
    timed, next_start = [], {}
    for start, length, pitch, velocity in sorted(notes, reverse=True):
        if (not math.isfinite(start + length) or start < 0 or length <= 0
                or not 0 <= pitch <= 127 or not 1 <= velocity <= 127):
            raise ValueError(f"{key} 音符超出有效范围。")
        a = tick(start)
        b = max(a + 1, tick(start + length))
        b = min(b, next_start.get(pitch, b))
        if b > a:
            next_start[pitch] = a
            timed.append((a, b, pitch, velocity, start))
    return timed[::-1]


def _wheel(channel, cents):
    value = min(16383, round(8192 + cents * 8192 / 200))
    return bytes([224 | channel, value & 127, value >> 7])


def _instrument(events, channel, program, has_bends):
    if not 0 <= program <= 127:
        raise ValueError("MIDI 音色超出有效范围。")
    events.append((0, 1, bytes([192 | channel, program])))
    if has_bends:
        # RPN 0 设置弯音范围为 ±2 个半音，随后取消参数选择。
        setup = [(101, 0), (100, 0), (6, 2), (38, 0), (101, 127), (100, 127)]
        for order, (controller, value) in enumerate(setup, 2):
            events.append((0, order, bytes([176 | channel, controller, value])))


def _note_events(events, timed, curves, tick, channel, spare):
    """独奏可用主通道。与其他音重叠时，弯音独占一个备用通道，用尽则只写音符。"""
    exported, busy, bent = [], {}, set()
    last_end = 0
    for i, (a, b, pitch, velocity, start) in enumerate(timed):
        points = {}
        for time, cents in curves.get((start, pitch), []):
            if not math.isfinite(time) or time < start or not -200 <= cents <= 200:
                raise ValueError("弯音时间或幅度超出有效范围。")
            when = tick(time)
            if when < b:
                points[when] = [time, cents]
        target = channel
        if points and (a < last_end or (i+1 < len(timed) and timed[i+1][0] < b)):
            target = next((c for c, end in busy.items() if end <= a), None)
            if target is None and spare:
                target = spare.pop()
            if target is None:
                points = {}
                target = channel
            else:
                busy[target] = b
        if points:
            bent.add(target)
            for when, (_, cents) in points.items():
                events.append((when, 10, _wheel(target, cents)))
            events.append((b, 9, _wheel(target, 0)))
            exported.append([start, pitch, [points[when] for when in sorted(points)]])
        events.append((a, 11, bytes([144 | target, pitch, velocity])))
        events.append((b, 8, bytes([128 | target, pitch, 0])))
        last_end = max(last_end, b)
    return exported, bent


def write_midi(path, notes, bpm, *, programs=None, bends=None, tempo_map=None,
               meter=None, cues=None, controls=None, shift=0, layout=None):
    """写入 Type 1 MIDI，不吸附节拍。返回实际写出的弯音，供试听页使用。"""
    if not isinstance(shift, int) or shift < 0:
        raise ValueError("无效的 MIDI 偏移。")
    tempo, tick = _tempo_track(bpm, tempo_map, meter=meter, cues=cues, shift=shift)
    tracks = [tempo]
    programs = {**PROGRAM, **dict.fromkeys(VOCALS, PROGRAM["vocals"]), **(programs or {})}
    channels = [i for i in range(16) if i != 9]
    keys = (key for key in notes if key not in PERCUSSION and key != "drums")
    melodic = {key: i for i, key in enumerate(keys)}
    spare = channels[len(melodic):][::-1]
    exported = {}
    for key, values in notes.items():
        name = key.encode("utf-8")
        events = [(0, 0, b"\xff\x03" + _delta(len(name)) + name)]
        channel, curves, port = 9, {}, None
        if key in melodic:
            bank, index = divmod(melodic[key], len(channels))
            channel = channels[index]
            if bank > 127:
                raise ValueError("MIDI 端口数超出范围。")
            if len(melodic) > len(channels):
                port = bank
                events.append((0, 0, bytes([255, 33, 1, port])))
            # 部分音源忽略端口。跨端口重用的通道一律不写弯音，避免连带其他声部。
            if not bank and index + len(channels) >= len(melodic):
                curves = {(t, p): points for t, p, points in (bends or {}).get(key, [])}
        timed = _timed_notes(key, values, tick)
        rendered, bent = _note_events(events, timed, curves, tick, channel, spare)
        if rendered:
            exported[key] = rendered
        if channel != 9:
            for target in bent | {channel}:
                _instrument(events, target, programs.get(key, 0), target in bent)
                for seconds, number, value in (controls or {}).get(key, []):
                    if (not math.isfinite(seconds) or seconds < 0
                            or number not in (7, 10, 11, 64) or not 0 <= value <= 127):
                        raise ValueError("无效的 MIDI 控制器事件。")
                    when = 0 if not seconds and number in (7, 10) else tick(seconds)
                    events.append((when, 8, bytes([176 | target, number, value])))
        if layout is not None:
            layout[key] = dict(track=len(tracks), channel=channel, port=port,
                               spare=sorted(bent - {channel}))
        tracks.append(_track(events))
    header = struct.pack(">4sIHHH", b"MThd", 6, 1, len(tracks), RESOLUTION)
    Path(path).write_bytes(header + b"".join(tracks))
    return exported
