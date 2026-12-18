"""逐轨估计音符并写入 Type 1 MIDI。所有时间均以原始音频起点为零。

使用 Spotify AB 的 Basic Pitch 0.4.0 原版 nmp.onnx（Apache-2.0）。
https://github.com/spotify/basic-pitch
窗口拼接、音符解码、鼓组起音估算及 MIDI 写出由本模块实现。
"""
import hashlib
import math
from pathlib import Path
import struct

import numpy as np


MODEL = Path(__file__).resolve().parent / "model" / "nmp.onnx"
SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
PROGRAM = {"guitar": 24, "piano": 0, "bass": 33, "vocals": 53}
PERCUSSION = {"kick": 36, "snare": 38, "hats": 42}
RATE, WINDOW, HOP = 22050, 43844, 256
# 两端各留约 0.17 秒上下文。用整数帧推进，避免窗口尾部的不足一帧累积成时间偏移。
MARGIN, STEP = 15, 142
OUTPUTS = ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"]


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


def _audio(parts, key, sr):
    if sr <= 0:
        raise ValueError("采样率必须为正数。")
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
    levels = np.empty(count, dtype=np.float32)
    for frame, mono in _windows(x, sr, count):
        length = min(STEP, count - frame)
        dst = slice(frame, frame + length)
        center = mono[MARGIN * HOP:(MARGIN + length) * HOP].reshape(length, HOP)
        levels[dst] = np.max(np.abs(center), axis=1)
        if levels[dst].max() <= 1e-6:
            continue
        note, onset = session.run(OUTPUTS, {"serving_default_input_2:0": mono[None, :, None]})
        strength[:, dst] = note[0, MARGIN:MARGIN + length].T
        attacks[:, dst] = onset[0, MARGIN:MARGIN + length].T
    # 模型逐窗归一化。按整轨电平排除被放大的残响、静音和极弱串音。
    strength[:, levels < max(1e-6, levels.max() * .003)] = 0
    return strength, attacks, levels


def _decode(strength, attacks, levels, duration, repeat_threshold):
    notes = []
    reference = max(float(levels.max()), 1e-6)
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
            if end - start < 6:
                continue
            cuts = [int(start)]
            for attack in peaks[np.searchsorted(peaks, start):np.searchsorted(peaks, end)]:
                if attack - start < 5 and end - attack >= 5:
                    cuts[0] = int(attack)
                elif (attack - cuts[-1] >= 6 and end - attack >= 6
                      and (onset[attack] >= repeat_threshold or values[attack-4:attack].min() < .45)):
                    cuts.append(int(attack))
            cuts.append(int(end))
            for a, b in zip(cuts, cuts[1:]):
                confidence = values[a:b]
                if confidence.max() < .45:
                    continue
                if confidence.max() < .68 and onset[max(0, a-2):a+5].max() < .46:
                    continue
                # 同时出现较强的低八度基音和较弱的二次泛音时，抑制后者。
                mean = float(confidence.mean())
                if pitch >= 33 and mean < .72 * strength[pitch - 33, a:b].mean():
                    continue
                volume = float(levels[a:b].max()) / reference
                velocity = round(127 * mean * volume ** .22)
                t = a * HOP / RATE
                stop = min(b * HOP / RATE, duration)
                notes.append([round(t, 5), round(stop - t, 5), pitch, max(1, min(127, velocity))])
    return sorted(notes)


def transcribe(parts, sr=44100):
    """返回四轨估算音符，每项为 [起点秒数, 时长秒数, MIDI 音高, 力度 1–127]。"""
    result = {key: [] for key in PROGRAM}
    session = None
    for key in PROGRAM:
        x = _audio(parts, key, sr)
        if x is None:
            continue
        if session is None:
            session = _load_model()
        # 同音连续吐字时，起音峰通常比拨弦或敲击琴键弱。
        repeat_threshold = .55 if key == "vocals" else .78
        result[key] = _decode(*_predict(session, x, sr), x.shape[1] / sr, repeat_threshold)
    return result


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


def transcribe_drums(parts, sr=44100):
    """在 split_drums 的三个子轨中估计敲击起音，镲类统一映射为闭镲。"""
    result = {key: [] for key in PERCUSSION}
    hop = max(1, round(.01 * sr))
    durations = {}
    envelopes = {}
    for key in PERCUSSION:
        x = _audio(parts, key, sr)
        if x is not None:
            durations[key] = x.shape[1] / sr
            envelopes[key] = _energy(x, hop)
    for key, energy in envelopes.items():
        # 用前 40 ms 的平均能量作基线，避免延音和尾响反复触发。
        padded = np.pad(energy, (4, 1))
        growth = energy - np.convolve(padded[:-2], [.25] * 4, mode="valid")
        peak = float(energy.max())
        hits = np.flatnonzero((growth > max(peak * .09, 1e-5)) & (growth > energy * .4)
                              & (energy > padded[3:-2]) & (energy >= padded[5:]))
        previous = -10
        for i in hits:
            if i - previous < (5 if key == "hats" else 8):
                continue
            # 同一个瞬态可能在其他两轨留下较弱的串音。按相邻 50 ms 排除重复触发。
            nearby = slice(max(0, i - 2), i + 3)
            leakage = {"kick": .05, "snare": .14, "hats": .02}[key]
            if any(energy[i] < leakage * other[nearby].max(initial=0)
                   for name, other in envelopes.items() if name != key):
                continue
            previous = i
            start = int(i)
            while start > i - 3 and start > 0 and energy[start-1] > energy[i] * .19:
                start -= 1
            end = int(i) + 1
            while end < min(len(energy), start + 25) and energy[end] > energy[i] * .18:
                end += 1
            a = start * hop / sr
            b = min(end * hop / sr, durations[key])
            velocity = round(120 * math.sqrt(energy[i] / peak))
            result[key].append([round(a, 5), round(b - a, 5), PERCUSSION[key], velocity])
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


def write_midi(path, notes, bpm):
    """写出共享速度和起点的多轨 MIDI，保留实际起音时间，不吸附节拍。"""
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError("BPM 必须为正数。")
    tempo = round(60_000_000 / bpm)
    if not 1 <= tempo <= 0xFFFFFF:
        raise ValueError("BPM 超出 MIDI 表示范围。")
    resolution = 960
    ticks_per_second = resolution * 1_000_000 / tempo
    tracks = [_track([(0, 0, b"\xff\x51\x03" + tempo.to_bytes(3, "big"))])]
    for index, key in enumerate((*PROGRAM, *PERCUSSION)):
        if key not in notes:
            continue
        channel = 9 if key in PERCUSSION else index
        events = [(0, 0, bytes([255, 3, len(key)]) + key.encode("ascii"))]
        if channel != 9:
            events.append((0, 1, bytes([192 | channel, PROGRAM[key]])))
        # 同一个键连弹必须先发 note-off，避免上一音的尾部截断下一音。
        next_start = {}
        for start, length, pitch, velocity in sorted(notes[key], reverse=True):
            if start < 0 or length <= 0 or not 0 <= pitch <= 127 or not 1 <= velocity <= 127:
                raise ValueError(f"{key} 音符超出有效范围。")
            a = round(start * ticks_per_second)
            b = max(a + 1, round((start + length) * ticks_per_second))
            b = min(b, next_start.get(pitch, b))
            if b <= a:
                continue
            next_start[pitch] = a
            events.append((a, 3, bytes([144 | channel, pitch, velocity])))
            events.append((b, 2, bytes([128 | channel, pitch, 0])))
        tracks.append(_track(events))
    header = struct.pack(">4sIHHH", b"MThd", 6, 1, len(tracks), resolution)
    Path(path).write_bytes(header + b"".join(tracks))
