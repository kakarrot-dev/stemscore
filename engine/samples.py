"""从已校验的 MuseScore General HQ 中提取离线试听需要的乐器采样。

只使用 SoundFont 2 的静态键区、力度层、调音、左右声道和循环信息。
音符包络、弯音和播放时钟统一由试听页调度。
"""
import base64
import io
import mmap
from pathlib import Path
import struct

import numpy as np
import soundfile as sf

from transcribe import PERCUSSION, PROGRAM

# 校谱时允许在任意鼓轨改为 drum_pitch 能识别的其他鼓件，采样仍只存一份。
DRUM_KEYS = {36, 38, 41, 42, 45, 46, 48, 54, 63, 64}


def _chunks(data, start, end):
    while start + 8 <= end:
        kind, size = struct.unpack_from('<4sI', data, start)
        start += 8
        if start + size > end:
            raise ValueError('采样音源数据块超出范围。')
        if kind == b'LIST':
            yield from _chunks(data, start + 4, start + size)
        else:
            yield kind, (start, start + size)
        start += size + (size & 1)


def _tables(data):
    if data[:4] != b'RIFF' or data[8:12] != b'sfbk' or struct.unpack_from('<I', data, 4)[0]+8 != len(data):
        raise ValueError('无效的 SoundFont 文件。')
    chunks = dict(_chunks(data, 12, len(data)))
    formats = {b'phdr': '<20sHHH12x', b'inst': '<20sH', b'shdr': '<20sIIIIIBbHH',
               b'pbag': '<H2x', b'ibag': '<H2x', b'pgen': '<Hh', b'igen': '<Hh'}
    if not (set(formats) | {b'smpl'}).issubset(chunks):
        raise ValueError('采样音源缺少必要的数据表。')
    result = {}
    for kind, fmt in formats.items():
        start, end = chunks[kind]
        if end <= start or (end-start) % struct.calcsize(fmt):
            raise ValueError('采样音源数据表长度异常。')
        result[kind] = list(struct.iter_unpack(fmt, data[start:end]))
    return chunks[b'smpl'], result


def _zones(tables, kind, index):
    # 预置与乐器各自的首个分区可以只提供默认值。局部参数覆盖本级全局参数。
    records = tables[kind]
    bags, gens = tables[kind[:1]+b'bag'], tables[kind[:1]+b'gen']
    terminal = 41 if kind == b'phdr' else 53
    begin, end = records[index][-1], records[index+1][-1]
    defaults = {}
    for j in range(begin, end):
        local = dict(gens[bags[j][0]:bags[j+1][0]])
        if j == begin and terminal not in local:
            defaults = local
        else:
            yield defaults | local


def _range(preset, instrument, key):
    a, b = preset.get(key, 0x7f00), instrument.get(key, 0x7f00)
    return max(a & 255, b & 255), min(a >> 8, b >> 8)


def _regions(tables, index):
    for preset in _zones(tables, b'phdr', index):
        for zone in _zones(tables, b'inst', preset[41]):
            lo, hi = _range(preset, zone, 43)
            vlo, vhi = _range(preset, zone, 44)
            if lo > hi or vlo > vhi:
                continue
            key = zone[53]
            _, start, stop, a, b, rate, root, correction, _, _ = tables[b'shdr'][key]
            start += zone.get(0, 0) + 32768*zone.get(4, 0)
            stop += zone.get(1, 0) + 32768*zone.get(12, 0)
            if zone.get(54, 0) & 1:
                a += zone.get(2, 0) + 32768*zone.get(45, 0)
                b += zone.get(3, 0) + 32768*zone.get(50, 0)
            else:
                a = b = start
            if rate <= 0 or not 0 <= start <= a <= b <= stop or start == stop:
                raise ValueError('采样长度、循环位置或采样率无效。')

            def value(operator):
                return zone.get(operator, 0) + preset.get(operator, 0)

            root = zone.get(58, root) - value(51) - (value(52) + correction)/100
            pan = max(-1., min(1., value(17)/500))
            # 同一采样可在不同力度区从不同位置起奏，例如大提琴。
            region = dict(lo=lo, hi=hi, vlo=vlo, vhi=vhi, root=root, sample=f'{start}-{stop}',
                          loopStart=(a-start)/rate, loopEnd=(b-start)/rate,
                          pan=pan, gain=10**(-value(48)/500))
            yield region, (start, stop, rate)


def _select(tables, index, pitches):
    covered, pairs = {}, {}
    regions = list(_regions(tables, index))
    if not regions:
        return
    if tables[b'phdr'][index][2] == 0:
        # 当整轨都在原生音域之外时，仍保留最近的音，供网页按实际音高移调。
        low = min(z['lo'] for z, _ in regions)
        high = max(z['hi'] for z, _ in regions)
        pitches = {min(high, max(low, p)) for p in pitches}
    softest = min(z['vlo'] for z, _ in regions)
    for zone, frames in regions:
        if not any(zone['lo'] <= p <= zone['hi'] for p in pitches):
            continue
        if softest > 1 and zone['vlo'] == softest:
            zone['vlo'] = 1  # 原声钢琴的最轻力度层从 3 开始，校谱允许输入 1 和 2。
        # 有些预置将同一录音按不同滤波、包络多次叠放。网页统一处理这些效果，
        # 不再同相重复触发。不同采样和微调音高的叠奏仍分别保留。
        voice = tuple(zone[k] for k in ('lo', 'hi', 'sample', 'root', 'pan'))
        used = covered.setdefault(voice, set())
        velocities = range(zone['vlo'], zone['vhi']+1)
        if used.issuperset(velocities):
            continue
        used.update(velocities)

        # 左右区的起音、音高、增益和循环完全相同时合成双声道，避免分开解码。
        pan = zone['pan']
        if abs(pan) == 1:
            start, stop, rate = frames
            pair = tuple(v for k, v in zone.items() if k not in ('pan', 'sample')) + (stop-start, rate)
            if not pairs.get((pair, -pan)):
                pairs.setdefault((pair, pan), []).append((zone, frames))
                continue
            right, right_frames = pairs[pair, -pan].pop()
            if pan > 0:
                zone, right = right, zone
                frames, right_frames = right_frames, frames
            zone.update(pan=0., sample=zone['sample']+'_'+right['sample'])
            yield zone, (frames, right_frames)
        else:
            yield zone, (frames,)
    for unmatched in pairs.values():
        for zone, frames in unmatched:
            yield zone, (frames,)


def _encode(data, smpl, channels):
    pcm = []
    for start, stop, rate in channels:
        if smpl[0] + 2*stop > smpl[1]:
            raise ValueError('采样音频超出范围。')
        pcm.append(np.frombuffer(data[smpl[0]+2*start:smpl[0]+2*stop], '<i2'))
    samples = np.stack(pcm, axis=-1)
    out = io.BytesIO()
    sf.write(out, samples, rate, format='FLAC', subtype='PCM_16', compression_level=.85)
    rms = np.sqrt(np.mean(samples[:max(1, rate//10)].astype(float)**2))/32768
    peak = max(float(samples.max()), -float(samples.min()))/32768
    return base64.b64encode(out.getbuffer()).decode('ascii'), (rms, peak)


def _balance(zones, levels, drum):
    # 以起音后 100 ms 的有效值和整段峰值共同约束增益。同一个键的所有力度
    # 使用同一标尺，保留轻重差异，并为同时触发的采样层留出余量。
    sums = np.zeros((128, 128, 2))
    for z in zones:
        span = sums[z['lo']:z['hi']+1, z['vlo']:z['vhi']+1]
        span += z['gain'] * np.asarray(levels[z['sample']])
    limit = (.14, .68) if drum else (.09, .43)
    for z in zones:
        rms, peak = sums[z['lo']:z['hi']+1].max(axis=(0, 1))
        z['gain'] *= float(min(limit[0]/max(rms, 1e-6), limit[1]/max(peak, 1e-6)))


def build_bank(path, tracks):
    """按本曲用到的音高保留完整力度层，共用采样只嵌入一次。"""
    zones, audio, levels = {}, {}, {}
    with Path(path).open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        smpl, tables = _tables(data)
        presets = {(bank, pg): i for i, (_, pg, bank, _) in enumerate(tables[b'phdr'][:-1])}
        for track in tracks:
            key = track['id']
            drum = key in PERCUSSION
            program = (128, 0) if drum else (0, track.get('program', PROGRAM.get(key)))
            pitches = {n[2] for n in track.get('notes', ())}
            if not pitches or program not in presets:
                continue
            if drum:
                pitches.update(DRUM_KEYS)
            chosen = []
            for zone, channels in _select(tables, presets[program], pitches):
                sample = zone['sample']
                if sample not in audio:
                    audio[sample], levels[sample] = _encode(data, smpl, channels)
                chosen.append(zone)
            if chosen:
                _balance(chosen, levels, drum)
                zones[key] = chosen
    return dict(zones=zones, audio=audio)
