"""可选的本地谱面复核与节拍跟踪。仅使用已安装并通过校验的权重。"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
from pathlib import Path
import sys

import numpy as np

from analysis_audio import _mono


BEAT_FILE = "beat_this-final0.ckpt"
BEAT_SHA = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"
MUSCRIPTOR_SHA = "ac80adbdf85d87231735fd948af7013441c0afced316c4e9067fd5d8a7fb97ec"

# MuScriptor 0.4 的 MT3_FULL_PLUS 名称、对应的 GM 音色和允许细化的录音类别。
# 一个类别可覆盖若干 GM 音色，选择代表音色，不推断乐器型号或具体演奏技法。
_TIMBRES = {
    "acoustic_guitar": ("木吉他", 25, ("guitar", "acoustic-guitar")),
    "clean_electric_guitar": ("清音电吉他", 27, ("guitar", "electric-guitar")),
    "distorted_electric_guitar": ("失真电吉他", 30, ("guitar", "electric-guitar")),
    "acoustic_bass": ("原声贝斯", 32, ("bass",)),
    "electric_bass": ("电贝斯", 33, ("bass",)),
    "acoustic_piano": ("原声钢琴", 0, ("piano", "acoustic-piano")),
    "electric_piano": ("电钢琴", 4, ("piano", "digital-piano")),
    "synth_lead": ("主奏合成器", 80, ("synth",)),
    "synth_pad": ("铺底合成器", 88, ("synth",)),
    "synth_strings": ("合成弦乐", 50, ("synth", "strings")),
    "soprano_and_alto_sax": ("高音或中音萨克斯", 65, ("saxophone", "woodwind")),
    "tenor_sax": ("次中音萨克斯", 66, ("saxophone", "woodwind")),
    "baritone_sax": ("上低音萨克斯", 67, ("saxophone", "woodwind")),
}


def _verify(file, checksum):
    if hashlib.file_digest(file, "sha256").hexdigest() != checksum:
        raise ValueError(f"{Path(file.name).name} 模型校验失败。")


def _signal(x, sr):
    if not np.isfinite(sr) or sr <= 0 or x.ndim != 2 or x.shape[0] != 2:
        raise ValueError("需要采样率有效的双声道音轨。")
    # 与和声分析一样，左右声道反相时保留单边，不让相消造成漏检。
    mono = _mono(x, 1)
    if not np.isfinite(mono).all():
        raise ValueError("音轨含有无效采样。")
    return mono


def _review(key, notes, events, duration):
    """按音高、起音和持续时间一对一复核，同一音符不能被多个候选重复计分。"""
    from muscriptor import NoteEndEvent

    times = defaultdict(list)
    lengths = {}
    for start, length, pitch, _ in sorted(notes):
        times[pitch].append(start)
        lengths[start, pitch] = length
    pairs, missing = [], defaultdict(list)
    seconds, matched = Counter(), Counter()
    hits = defaultdict(set)
    for index, event in enumerate(events):
        if not isinstance(event, NoteEndEvent):
            continue
        onset = event.start_event
        instrument, start = onset.instrument, onset.start_time
        length = min(event.end_time, duration) - start
        if (instrument == "drums" or not np.isfinite(start + length)
                or start < 0 or length <= 0 or not 21 <= onset.pitch <= 108):
            continue
        seconds[instrument] += length
        starts = times[onset.pitch]
        nearby = starts[bisect_left(starts, start - .08):bisect_right(starts, start + .08)]
        if not nearby and length >= .18:
            missing[instrument].append((float(start), float(length), int(onset.pitch)))
        for t in nearby:
            original = lengths[t, onset.pitch]
            overlap = min(t + original, start + length) - max(t, start)
            if overlap < .5 * max(original, length):
                continue
            cost = abs(t-start) + .05 * abs(original-length) / max(original, length)
            pairs.append((cost, index, (t, onset.pitch), instrument, overlap))

    confirmed, used = set(), set()
    for _, index, note, instrument, overlap in sorted(pairs):
        if index in used or note in confirmed:
            continue
        used.add(index)
        confirmed.add(note)
        matched[instrument] += overlap
        hits[instrument].add(note[0])

    if seconds:
        winner, total = seconds.most_common(1)[0]
        ratio = total / seconds.total()
        starts = hits[winner]
        # 事件不提供概率。ratio 仅为时长占比，单个和弦或几下短串音不构成证据。
        if (winner in _TIMBRES and key in _TIMBRES[winner][2] and ratio >= .85
                and matched[winner] >= max(1., .5 * total) and len(starts) >= 4
                and max(starts) - min(starts) >= 1.5):
            name, program, _ = _TIMBRES[winner]
            candidate = dict(name=name, program=program, instrument=winner, ratio=round(ratio, 3))
            return confirmed, candidate, missing[winner]
    return confirmed, None, []


def _pitch_velocity(signal, sr, peak, start, length, pitch):
    """核实起音前后的基频增量和延音。持续音、宽带噪声、较低音的泛音均不补录。"""
    hz = 440 * 2 ** ((pitch-69) / 12)
    a, b = round(start * sr), round((start + length) * sr)
    size = min(round(.3 * sr), (b-a) * 3 // 5)
    if size * hz < 12 * sr or hz >= .45 * sr:
        return 0
    before = np.pad(signal[max(0, a-size):a], (max(0, size-a), 0))
    offsets = np.linspace(a, b-size, min(9, max(3, (b-a+size-1)//size)), dtype=int)
    frames = np.stack([before, *(signal[i:i+size] for i in offsets)])
    window = np.hanning(size)
    fft = 2 ** (4*size - 1).bit_length()
    spectrum = np.abs(np.fft.rfft(frames * window, n=fft)) * (2/window.sum())
    target = hz * fft / sr
    lo, hi = round(.93 * target), round(1.07 * target)
    bins = lo + spectrum[1:, lo:hi+1].argmax(axis=1)
    magnitude = spectrum[np.arange(1, len(frames)), bins]
    lower = np.rint(target / np.arange(2, 6)).astype(int)
    if (np.any(np.abs(bins/target - 1) > .022)
            or np.any(magnitude < np.maximum(.18 * spectrum[1:].max(axis=1), .015 * peak))
            or np.any(spectrum[1:, lower].max(axis=1) > .5 * magnitude)
            or spectrum[0, lo:hi+1].max() > .35 * magnitude[0]):
        return 0
    return min(120, round(120 * np.sqrt(float(magnitude[0]) / peak)))


def _recover(notes, missing, signal, sr):
    """只恢复原谱空隙中独立发声的候选，不用模型猜测填充和弦或改动已有音符。"""
    ordered = sorted(notes)
    starts = [n[0] for n in ordered]
    ends = np.maximum.accumulate([n[0] + n[1] for n in ordered])
    peak = max(float(signal.max()), -float(signal.min()))
    recovered = []
    previous_end = 0.
    for start, length, pitch in sorted(set(missing)):
        i = bisect_left(starts, start + length)
        if start < previous_end or (i and ends[i-1] > start):
            continue
        velocity = _pitch_velocity(signal, sr, peak, start, length, pitch)
        if velocity:
            recovered.append([round(start, 5), round(length, 5), pitch, velocity])
            previous_end = start + length
    return recovered


def _prune(notes, matches):
    """只剔除已确认起音附近的短促疑似泛音或弱串音，不根据模型分歧补音或移调。"""
    confirmed = sorted(n for n in notes if (n[0], n[2]) in matches)
    starts = [n[0] for n in confirmed]
    keep = []
    for note in notes:
        start, length, pitch, velocity = note
        nearby = confirmed[bisect_left(starts, start - .08):bisect_right(starts, start + .08)]
        if (length <= .18 and (start, pitch) not in matches
                and any(d >= 2 * length and v >= velocity
                        and (pitch - p in (12, 19, 24) or v >= 2 * velocity)
                        for _, d, p, v in nearby)):
            continue
        keep.append(note)
    return keep


def refine(parts, notes, bends, sr, model_dir, *, identities=None):
    """复核各独立旋律轨，保留音符及弯音，将有充分支持的细分类别写入 identities。"""
    path = Path(model_dir) / "muscriptor-medium" / "model.safetensors"
    if not path.is_file() or not any(notes.get(key) for key in parts):
        return notes, bends
    with path.open("rb") as weights:
        _verify(weights, MUSCRIPTOR_SHA)
    from muscriptor import TranscriptionModel
    import torch

    # Path 只走本地加载分支。直接读取事件，避免自动检测速度、下载权重和移动起音。
    model = TranscriptionModel.load_model(weights_path=path)
    result, curves = notes.copy(), bends.copy()
    for key, x in parts.items():
        if not notes.get(key):
            continue
        signal = _signal(x, sr)
        if not signal.size or np.ptp(signal) <= 1e-6:
            continue
        # 模型逐窗打印耗时，标准输出留给分轨进度协议。
        with redirect_stdout(sys.stderr):
            events = model.transcribe((torch.from_numpy(signal), sr))
            matches, candidate, missing = _review(key, notes[key], events, len(signal) / sr)
        kept = _prune(notes[key], matches)
        if candidate and missing:
            recovered = _recover(notes[key], missing, signal, sr)
            if recovered:
                candidate['recovered'] = len(recovered)
                kept = sorted(kept + recovered)
        if identities is not None and candidate:
            identities[key] = candidate
        result[key] = kept
        if key in bends:
            ids = {(n[0], n[2]) for n in kept}
            curves[key] = [b for b in bends[key] if (b[0], b[1]) in ids]
    return result, curves


def _tempo_map(beats):
    """用实测拍间距生成分段速度。保留秒坐标，首段从音频零点生效。"""
    periods = np.diff(beats)
    if len(periods) < 3:
        return []
    # 只用连续、相近的实测间距拟合速度。漏拍或多检处不插值，避免凭空加减速。
    size = min(4, len(periods))
    windows = np.lib.stride_tricks.sliding_window_view(periods, size)
    stable = ((windows.min(axis=1) >= .2) & (windows.max(axis=1) <= 2)
              & (np.ptp(windows, axis=1) <= .08 + 1e-8))
    indices = np.flatnonzero(np.convolve(stable, np.ones(size)))
    if len(indices) < .6 * len(periods):
        return []
    elapsed = np.r_[0., periods[indices].cumsum()]
    # 模型的帧间隔为 20 ms。只在恒速拟合累积偏差超过三帧时分段，避免逐拍抖动。
    pending = [(0, len(indices))]
    result = []
    while pending:
        a, b = pending.pop()
        period = (elapsed[b] - elapsed[a]) / (b - a)
        if b - a >= 6:
            error = abs(elapsed[a+3:b-2] - elapsed[a] - period * np.arange(3, b-a-2))
            if error.max() > .06:
                split = a + 3 + int(error.argmax())
                pending.extend([(split, b), (a, split)])
                continue
        result.append([float(beats[indices[a]]) if a else 0., round(60 / float(period), 4)])
    return result


def beat_grid(x, sr, model_dir):
    """Beat This! 返回实际检测到的拍点和重拍，证据不足时不创建拍速图。"""
    path = Path(model_dir) / BEAT_FILE
    if not path.is_file():
        return {}
    signal = _signal(x, sr)
    empty = dict(beats=[], downbeats=[], tempoMap=[])
    duration = len(signal) / sr
    if duration < 1 or np.ptp(signal) <= 1e-6:
        return empty
    with path.open("rb") as weights:
        _verify(weights, BEAT_SHA)
        from beat_this.inference import Audio2Beats

        # 库把不存在的文件名当成远程模型名，因此直接传入已校验的文件句柄。
        weights.seek(0)
        tracker = Audio2Beats(checkpoint_path=weights)
    beats, downbeats = tracker(signal, sr)
    beats = np.unique(beats[(beats >= 0) & (beats < duration)])
    tempo = _tempo_map(beats)
    if not tempo:
        return empty
    return dict(beats=beats.tolist(), downbeats=np.intersect1d(beats, downbeats).tolist(),
                tempoMap=tempo)
