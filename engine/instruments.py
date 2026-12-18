"""从 Mega 53 的重叠估计中筛出可独听的乐器，不把类别数当作实际轨数。"""
from itertools import combinations
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from models import CONFIG_SHA, MEGA_SHA, verified
from timbre import window_similarity

# 仅列出可转为有音高音符的输出。鼓已有独立的瞬态分离和起音检测。
# 播放时与原六轨中对应的父轨互斥，音色号为从零开始的 GM Program。
INSTRUMENTS = {
    'acoustic-guitar': ('木吉他', 'guitar', 25),
    'electric-guitar': ('电吉他', 'guitar', 27),
    'dobro': ('共鸣吉他', 'guitar', 25),
    'acoustic-piano': ('钢琴分轨', 'piano', 0),
    'digital-piano': ('电钢琴', 'piano', 4),
    'double-bass': ('低音提琴', 'bass', 43),
    'lead-vocal': ('主唱', 'vocals', 53),
    'back-vocal': ('和声人声', 'vocals', 52),
    'accordion': ('手风琴', 'other', 21),
    'banjo': ('班卓琴', 'other', 105),
    'bassoon': ('巴松管', 'other', 70),
    'bells': ('钟声', 'other', 14),
    'cello': ('大提琴', 'other', 42),
    'clarinet': ('单簧管', 'other', 71),
    'flute': ('长笛', 'other', 73),
    'french-horn': ('圆号', 'other', 60),
    'glockenspiel': ('钟琴', 'other', 9),
    'harmonica': ('口琴', 'other', 22),
    'harp': ('竖琴', 'other', 46),
    'harpsichord': ('羽管键琴', 'other', 6),
    'mandolin': ('曼陀林', 'other', 25),
    'marimba': ('马林巴', 'other', 12),
    'oboe': ('双簧管', 'other', 68),
    'organ': ('风琴', 'other', 19),
    'saxophone': ('萨克斯', 'other', 65),
    'sitar': ('西塔琴', 'other', 104),
    'synth': ('合成器', 'other', 80),
    'timpani': ('定音鼓', 'other', 47),
    'trombone': ('长号', 'other', 57),
    'trumpet': ('小号', 'other', 56),
    'tuba': ('大号', 'other', 58),
    'ukulele': ('尤克里里', 'other', 24),
    'viola': ('中提琴', 'other', 41),
    'violin': ('小提琴', 'other', 40),
    'strings': ('弦乐合轨', 'other', 48),
    'brass': ('铜管合轨', 'other', 61),
    'woodwind': ('木管合轨', 'other', 73),
}

SECTIONS = {
    'strings': {'violin', 'viola', 'cello', 'double-bass'},
    'brass': {'french-horn', 'trombone', 'trumpet', 'tuba'},
    'woodwind': {'bassoon', 'clarinet', 'flute', 'oboe', 'saxophone'},
}
DRUM_HEADS = {'kick': 'kick', 'snare': 'snare', 'hh': 'hats',
              'toms': 'toms', 'tambourine': 'tambourine', 'congas': 'congas',
              'percussion': 'percussion'}


def take_drum_guides(candidates):
    """鼓件只参与鼓组内的分配，不进入其他乐器的音色筛选。"""
    return {name: candidates.pop(k) for k, name in DRUM_HEADS.items() if k in candidates}


def _load(folder, *, vocals=False, drum_heads=True, reference=False):
    weights, config = folder / 'mega.ckpt', folder / 'mega.yaml'
    if not verified(weights, MEGA_SHA) or not verified(config, CONFIG_SHA):
        raise ValueError('Mega 53 模型或配置未通过校验，请重新运行模型安装脚本。')
    from bs_roformer import get_model_from_config
    from bs_roformer.bs_roformer import MaskEstimator

    # 官方配置中两个 tuple 仅作整数序列使用，不加载 Python 对象。
    data = yaml.safe_load(config.read_text().replace('!!python/tuple', ''))
    cfg = data['model']
    names = ['acoustic-piano' if k == 'piano' else k for k in data['training']['instruments']]
    # 0.1.5 的构造器固定按四倍宽度建输出层，Mega v1 的权重是两倍。
    # 在 meta 上创建输出层，再严格匹配所有参数，避免先分配整份随机权重。
    model = get_model_from_config('bs_roformer', SimpleNamespace(
        model={**cfg, 'num_stems': 0, 'zero_dc': True}))
    with torch.device('meta'):
        model.mask_estimators = torch.nn.ModuleList(
            MaskEstimator(dim=cfg['dim'], dim_inputs=model.band_split.dim_inputs,
                          depth=cfg['mask_estimator_depth'],
                          mlp_expansion_factor=cfg['mlp_expansion_factor']) for _ in names)
    state = torch.load(weights, map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(state, assign=True)
    # 各输出头彼此独立，只保留实际使用的头，避免展开全部 53 轨。
    if reference:
        # 总人声头单独读取混音，只作串音核对。乐器头仍只读取已分开的伴奏。
        use = ['vocal']
    else:
        # 旧转谱传 True 使用全部鼓件头，组合试听只请求具体鼓件。
        drums = DRUM_HEADS if drum_heads is True else drum_heads or ()
        use = [k for k in names if (k in INSTRUMENTS and (INSTRUMENTS[k][1] == 'vocals') == vocals)
               or (not vocals and k in drums)]
    model.mask_estimators = torch.nn.ModuleList(
        head for key, head in zip(names, model.mask_estimators) if key in use)
    return model.eval().float(), use


def _energy(x):
    return float(np.einsum('ij,ij->', x, x, dtype=np.float64))


def _similarity(a, b, ea, eb):
    # 共用同一录音的两个估计常有不同增益，不能只比较采样值或音量。
    dot = np.einsum('ij,ij->', a, b, dtype=np.float64)
    return float(abs(dot) / max(1e-12, np.sqrt(ea * eb)))


def _frame_dot(a, b, size):
    n = a.shape[1] // size * size
    x = a[:, :n].reshape(2, -1, size)
    y = b[:, :n].reshape(2, -1, size)
    dot = np.einsum('ijk,ijk->j', x, y, dtype=np.float64)
    if n < a.shape[1]:
        tail = np.einsum('ij,ij->', a[:, n:], b[:, n:], dtype=np.float64)
        dot = np.append(dot, tail)
    return dot


def _local_similarity(a, b, sr):
    # 两轨在不同段落交替占主导时，整曲相关性会掩盖局部复制。
    # 只在两轨都有信号的 100 ms 窗中比较，不让长静音影响判断。
    size = round(sr / 10)
    ex, ey = _frame_dot(a, a, size), _frame_dot(b, b, size)
    active = (ex > ex.max(initial=0) * 1e-4) & (ey > ey.max(initial=0) * 1e-4)
    if not active.any():
        return 0.
    return np.median(np.abs(_frame_dot(a, b, size)[active]) / np.sqrt(ex[active] * ey[active]))


def _matched_pairs(reference, estimates):
    by_pitch = {}
    for event in sorted(estimates, reverse=True):
        by_pitch.setdefault(event[2], []).append(event)
    for note in reference:
        start, _, pitch, _ = note
        candidates = by_pitch.get(pitch, [])
        while candidates and candidates[-1][0] < start - .08:
            candidates.pop()
        if candidates and candidates[-1][0] <= start + .08:
            yield note, candidates.pop()


def matching_notes(reference, estimates):
    """相同音高、起音相差不超过 80 ms 的一对一匹配，保留原有时值和力度。"""
    return [n for n, _ in _matched_pairs(reference, estimates)]


def _copied_pitch(left, right, sr, pitch, start, stop, continuation=False):
    """只有同音高附近相位一致，才返回两边的局部能量。"""
    i, j = round(start * sr), round(min(stop, start + .24) * sr)
    pair = np.stack([x[:, i:j] for x in (left, right)])
    size = pair.shape[-1]
    if size < .05 * sr:
        return None
    # 只看基频与前三个泛音。和弦总能量容易掩盖真实齐奏或重复的单个音。
    center = 440 * 2 ** ((pitch - 69) / 12) * size / sr
    bins = np.rint(center * np.arange(1, 5)).astype(int)
    bins = np.unique(bins[:, None] + [-1, 0, 1])
    bins = bins[(bins > 0) & (bins < size // 2)]
    a, b = np.fft.rfft(pair * np.hanning(size))[..., bins]
    ea, eb = np.vdot(a, a).real, np.vdot(b, b).real
    corr = abs(np.vdot(a, b).real) / max(1e-12, np.sqrt(ea * eb))
    if corr < .75:
        return None
    if not continuation and corr < .9:
        # 泛音可能与同时演奏的其他音重叠，基频相位需单独吻合。
        fundamental = np.abs(bins - round(center)) <= 1
        x, y = a[:, fundamental], b[:, fundamental]
        if abs(np.vdot(x, y).real) <= .9 * np.linalg.norm(x) * np.linalg.norm(y):
            return None
    return ea, eb


def overlapping(keys, extra, notes, sr):
    """音符和波形同时高度重叠才视为串音，避免把真实的齐奏直接合并。"""
    for left, right in combinations(keys, 2):
        minimum = .4 * min(len(notes[left]), len(notes[right]))
        copies = 0
        for a, b in _matched_pairs(notes[left], notes[right]):
            start, stop = max(a[0], b[0]), min(a[0] + a[1], b[0] + b[1])
            if _copied_pitch(extra[left], extra[right], sr, a[2], start, stop):
                copies += 1
                if copies >= minimum:
                    return True
    return False


def _independent(note, source, others, sr):
    """补音需要明显的基频和新起音，且同一频带没有在别的轨道中演奏。"""
    start, duration, pitch, _ = note
    begin = round(start * sr)
    length = min(round(min(duration, .2) * sr), source.shape[-1] - begin)
    if length < .08 * sr:
        return False
    window = np.hanning(length)
    center = 440 * 2 ** ((pitch - 69) / 12) * length / sr
    width = max(1.5, .029 * center)
    band = slice(max(1, int(np.ceil(center - width))), int(center + width) + 1)

    def fundamental(segment):
        spectrum = np.fft.rfft(segment * window)[..., band]
        return 2 * np.vdot(spectrum, spectrum).real / length

    section = slice(begin, begin + length)
    clip = source[:, section]
    power = fundamental(clip)
    if power < max(1e-8 * length, .1 * _energy(clip * window)):
        return False
    before = source[:, max(0, begin - length):begin]
    if before.shape[-1] < length:
        before = np.pad(before, ((0, 0), (length - before.shape[-1], 0)))
    if power < 2 * fundamental(before):
        return False
    return all(fundamental(x[:, section]) < .15 * power for x in others)


def _phrases(keys, notes):
    # 将相邻起音留在同一段内，避免时间窗边界恰好切开两个模型对同一次起音的估计。
    events = sorted((n[0], k, n) for k in keys for n in notes.get(k, ()))
    section = {}
    for start, key, note in events:
        if section and (start - last > .6 or (start - first > 1.5 and start - last > .08)):
            yield section
            section = {}
        if not section:
            first = start
        section.setdefault(key, []).append(note)
        last = start
    if section:
        yield section


def resolve_families(notes, audio, families, sr):
    """仅回退冲突的乐器和片段；父轨只补子轨未覆盖的事件。"""
    resolved = notes.copy()
    review = {}
    for parent, keys in families.items():
        if not keys:
            continue
        missing = [k for k in keys if not notes.get(k)]
        for k in missing:
            review[k] = '细分录音未检出可靠音符'
        for k in [parent, *keys]:
            resolved[k] = []
        for section in _phrases([parent, *keys], notes):
            combined = section.pop(parent, [])
            active = list(section)
            ambiguous = set()
            for a, b in combinations(active, 2):
                if overlapping((a, b), audio, section, sr):
                    ambiguous.update((a, b))
            for k in ambiguous:
                review[k] = '局部音色归属不清，已排除重叠片段'
            if parent != 'other' and missing and combined and len(active) == 1:
                # 某条细分轨完全没有谱面，合轨还能检出缺失的音符时保留原演奏。
                if len(matching_notes(combined, section[active[0]])) < len(combined):
                    ambiguous.update(active)
                    review[parent] = '部分细分轨漏音，相关片段沿用合轨'
                    review[active[0]] = '同组细分轨漏音，相关片段沿用合轨'
            kept = []
            for k in active:
                if k not in ambiguous:
                    resolved[k].extend(section[k])
                    kept.extend(section[k])
            if not combined:
                continue
            duplicates = {(n[0], n[2]) for n in matching_notes(combined, kept)}
            unique = [n for n in combined if (n[0], n[2]) not in duplicates]
            if parent == 'other':
                # 其他伴奏含残响，只有发生冲突且能在细分轨复核时才采用合轨。
                if ambiguous and unique:
                    matched = matching_notes(unique, (n for k in ambiguous for n in section[k]))
                    if len(matched) >= .75 * len(unique):
                        resolved[parent].extend(matched)
                        review[parent] = '音色待核，仅保留细分轨也检出的音符'
            elif ambiguous or len(missing) == len(keys):
                resolved[parent].extend(unique)
            else:
                for n in unique:
                    if _independent(n, audio[parent], (audio[k] for k in keys), sr):
                        resolved[parent].append(n)
    return resolved, review


def suppress_bleed(notes, audio, sr):
    """在相邻起音的同音高中，仅排除相位一致、明显较弱的副本。"""
    # 同一件乐器也可能同时泄漏进两个基础轨。整轨的起音和局部波形
    # 都反复吻合时，剔除弱副本，避免把串音里的泛音单独留下。
    notes = notes.copy()
    audible = [k for k in notes if notes[k]]
    power = {k: _energy(audio[k]) for k in audible}
    keep = []
    for key in sorted(audible, key=power.get, reverse=True):
        for other in keep:
            matched = matching_notes(notes[key], notes[other])
            if len(notes[key]) < 4 or len(matched) < .5 * len(notes[key]):
                continue
            if (_similarity(audio[key], audio[other], power[key], power[other]) > .98
                    or (power[key] < .2 * power[other]
                        and _local_similarity(audio[key], audio[other], sr) >= .65)):
                # 高度重复的两条录音也可能各有独奏，不能按全曲相似度整轨删除。
                duplicates = {(n[0], n[2]) for n in matched}
                notes[key] = [n for n in notes[key] if (n[0], n[2]) not in duplicates
                              and _independent(n, audio[key], [audio[other]], sr)]
                if not notes[key]:
                    break
        if notes[key]:
            keep.append(key)
    notes = {k: notes[k] for k in notes if k in keep}
    by_pitch = {}
    for key, events in notes.items():
        for start, duration, pitch, _ in events:
            by_pitch.setdefault(pitch, []).append((start, start + duration, key))
    rejected = set()
    for pitch, events in by_pitch.items():
        events.sort()
        tails = {}
        for i, (start, stop, key) in enumerate(events):
            for j in range(i + 1, len(events)):
                onset, end, other = events[j]
                if onset > stop - .05:
                    break
                if other == key:
                    continue
                # 同一长音在弱轨有时会被切成多个短音。仅延续已证实的副本，
                # 中间出现停顿或相位不再一致时重新视为独立演奏。
                continuation = onset - start > .06
                if continuation and abs(onset - tails.get((key, start, other), -1)) > .04:
                    continue
                power = _copied_pitch(audio[key], audio[other], sr, pitch, onset,
                                      min(end, stop), continuation)
                if not power:
                    continue
                ea, eb = power
                # 弱声部若仍在独立延音，就不能据同时起音删掉它。
                if not continuation and ea < .12 * eb and stop <= end + .08:
                    rejected.add((key, start, pitch))
                    tails[other, onset, key] = stop
                elif eb < .12 * ea and end <= stop + .08:
                    rejected.add((other, onset, pitch))
                    tails[key, start, other] = end
    return {k: [n for n in events if (k, n[0], n[2]) not in rejected]
            for k, events in notes.items()}


def _window_dot(a, b, sr):
    """两秒窗、一步一秒，末窗对齐曲尾。逐秒求积，避免拷贝整首录音。"""
    n = a.shape[-1]
    if n <= 2 * sr:
        return np.array([np.einsum('ij,ij->', a, b, dtype=np.float64)])
    stop = n // sr * sr
    dot = _frame_dot(a[:, :stop], b[:, :stop], sr)
    windows = dot[:-1] + dot[1:]
    if stop < n:
        tail = np.einsum('ij,ij->', a[:, -2*sr:], b[:, -2*sr:], dtype=np.float64)
        windows = np.append(windows, tail)
    return windows


def _mask_windows(x, valid, size, sr, inplace):
    """未通过归属校验的片段静音，边缘做短淡化。只对暂存的候选录音原地处理。"""
    y = x if inplace else x.copy()
    edge = max(1, round(.005 * sr))
    fade = np.linspace(0, 1, edge, dtype='f')
    changes = np.flatnonzero(np.diff(np.r_[True, valid, True])) * size
    for start, end in changes.reshape(-1, 2):
        y[:, start:end] = 0
        if start:
            y[:, start-edge:start] *= fade[::-1]
        if end < y.shape[-1]:
            y[:, end:end+edge] *= fade[:y.shape[-1]-end]
    return y


def _piano_windows(valid, agreement, energy, parent_energy):
    """仅在两侧均确认的钢琴声之间，保留短暂跌出归属门限的原录音。"""
    accepted = valid & (agreement >= .4 * energy)
    # 弱证据只容许 1–2 个 200 ms 窗。能量、串音的否决仍然有效。
    near = valid & (agreement >= .34 * energy) & (agreement >= .45 * np.sqrt(energy * parent_energy))
    anchors = np.flatnonzero(accepted)
    for left, right in zip(anchors, anchors[1:]):
        if 2 <= right - left <= 3 and near[left+1:right].all():
            span = energy[left:right+1]
            if span.min() >= .25 * span.max():
                accepted[left+1:right] = True
    return accepted


def _section_copies(candidates, power, size):
    """在切片前排查合奏标签对其他乐器的重复估计，保留不相似的独奏。"""
    copies = {}
    for section in SECTIONS.keys() & candidates.keys():
        energy = power[section]
        for key, audio in candidates.items():
            if key in SECTIONS[section] or INSTRUMENTS[key][1] == 'other':
                continue
            if power[key].sum() < .4 * energy.sum():
                continue
            dot = _frame_dot(candidates[section], audio, size)
            common = (power[key] > 0) & (np.abs(dot) > .8 * np.sqrt(energy * power[key]))
            if energy[common].sum() > .8 * energy.sum():
                copies[section] = copies.get(section, False) | common
    return copies


def refine_groups(candidates, parents, sr=44100):
    """两次估计一致时，尝试用连续候选消除吉他和键盘互串。保持伴奏逐样本不变。"""
    if not all(k in parents for k in ('piano', 'guitar', 'other')):
        return {}
    size = round(.2 * sr)
    proposals = {}
    for family in ('guitar', 'piano'):
        members = {k: x for k, x in candidates.items() if INSTRUMENTS[k][1] == family}
        if not members:
            continue
        power = {k: _frame_dot(x, x, size) for k, x in members.items()}
        primary = max(power, key=lambda k: power[k].sum())
        # 不叠加全程只是主音色弱副本的输出头。另一音色需有自己主导的片段。
        keys = [primary] + [k for k, e in power.items() if k != primary
                            and np.count_nonzero((e > power[primary]) & (e > .01 * e.max())) >= 3]
        proposal = members[primary].copy()
        for k in keys[1:]:
            proposal += members[k]
        reference = parents[family]
        a = _frame_dot(proposal, proposal, size)
        b = _frame_dot(reference, reference, size)
        dot = _frame_dot(proposal, reference, size)
        shared = (a >= .08*b) & (dot > .4*np.sqrt(a*b))
        if (b.sum() > 0 and .4*b.sum() <= a.sum() <= 2.5*b.sum()
                and dot.sum() > .65 * np.sqrt(a.sum()*b.sum())
                and b[shared].sum() > .9*b.sum() and a[shared].sum() > .8*a.sum()):
            # 只移动差量。整段相符也可能夹杂局部极性相反的误估。
            proposal -= reference
            safe = dot >= -.5 * np.sqrt(a*b)
            if not safe.all():
                _mask_windows(proposal, safe, size, sr, True)
            proposals[family] = (proposal, keys)
    if not proposals:
        return {}
    # 两组一起核对，避免只把重叠的声音挪进「其他伴奏」。
    source = parents['other']
    changes = [change for change, _ in proposals.values()]
    moved = sum(changes[1:], changes[0])
    energy = _frame_dot(moved, moved, size)
    # 余量总能量下降仍可能在一段中移走过多声音，留下强反相副本。
    safe = (energy <= 1e-10) | (_frame_dot(moved, source, size) >= .98*energy)
    del moved
    residual = source.copy()
    for change, _ in proposals.values():
        if not safe.all():
            _mask_windows(change, safe, size, sr, True)
        residual -= change
    if _energy(residual) >= .9 * _energy(source):
        return {}
    for family, (change, _) in proposals.items():
        change += parents[family]
        parents[family] = change
    parents['other'] = residual
    return {k: keys for k, (_, keys) in proposals.items()}


def _candidate_conflicts(key, x, peer, y, valid, agreement, power, size, sr):
    e, other = power[key], power[peer]
    dot = _frame_dot(x, y, size)
    norm = np.sqrt(e * other)
    conflict = np.abs(dot) > np.where(e < .15*other, .5, .65) * norm
    family = INSTRUMENTS[key][1]
    if family != INSTRUMENTS[peer][1]:
        return conflict
    related = family != 'other' or any({key, peer} <= members for members in SECTIONS.values())
    # 同音齐奏时基频往往同相。父轨减去已选候选后还支持这一音色，
    # 才用泛音差异复核；仅有音量或极性差异不足以放行。
    supported = agreement - dot >= .4*e
    unison = related & conflict & supported & (dot > 0) & (dot < .94*norm)
    # 主候选可能本身就偏弱。父轨还有余量也要复核与主候选相关的弱副本。
    delayed = ~conflict & (e <= other) & (~supported | (np.abs(dot) > .1*norm))
    frames = np.flatnonzero(valid & (unison | delayed))
    if frames.size:
        affinity, correlation = window_similarity(x, y, frames, size, sr)
        conflict[frames] = (unison[frames] & (affinity >= .94)) | (correlation >= .975)
    return conflict


def _resolve_sections(selected, power, size, sr, inplace):
    """在同一段落只保留合奏或成员。独奏足够清楚时，不受其他段落合奏强弱影响。"""
    for group, members in SECTIONS.items():
        keys = [k for k in selected if k in members]
        if group not in selected or not keys:
            continue
        reference = power[group]
        energy = sum(power[k] for k in keys)
        for a, b in combinations(keys, 2):
            energy += 2 * _frame_dot(selected[a], selected[b], size)
        dot = sum(_frame_dot(selected[k], selected[group], size) for k in keys)
        # 相邻窗共同判断，避免把独奏的某一次弱起音单独改回合轨。
        def local(values):
            return np.convolve(np.pad(values, 1), [.25, .5, .25], 'valid')

        mix, parts = local(reference), local(np.maximum(0., energy))
        covered = (parts >= .5*mix) & (local(dot) >= .8 * np.sqrt(parts*mix))
        use_parts = (reference == 0) | (covered & (energy > 0))
        for k in [group, *keys]:
            keep = ~use_parts if k == group else use_parts
            if not np.any(keep & (power[k] > 0)):
                del selected[k]
            elif np.any(~keep & (power[k] > 0)):
                selected[k] = _mask_windows(selected[k], keep, size, sr, inplace)


def select(candidates, parents, sr=44100, *, inplace=False):
    """仅在同一段内检查能量、归属和串音，允许短暂独奏通过筛选。"""
    if not candidates:
        return {}
    # 长窗用于过门限和整组覆盖检查，短窗负责实际归属，避免一次独奏放行整曲串音。
    size = max(1, round(.2 * sr))
    power = {k: _frame_dot(v, v, size) for k, v in {**parents, **candidates}.items()}
    copies = _section_copies(candidates, power, size)
    selected = {}
    for key in sorted(candidates, key=lambda k: power[k].sum(), reverse=True):
        parent = INSTRUMENTS[key][1]
        x = candidates[key]
        e = power[key]
        agreement = _frame_dot(x, parents[parent], size)
        # 强合奏中的弱音若连续两窗都能在父轨按原电平找到，可放宽到活动检测的 −32 dB。
        weak = ((e >= 10**(-32/10) * power[parent]) & (e > 1e-9)
                & (agreement >= .75*e) & (agreement <= 1.25*e))
        sustained = weak & (np.r_[False, weak[:-1]] | np.r_[weak[1:], False])
        valid = ((e >= .003 * power[parent]) | sustained) & (e > max(1e-9, .001 * e.max()))
        if key in copies:
            valid &= ~copies[key]
        if key != 'acoustic-piano':
            valid &= agreement >= .4 * e
        for k, y in {**parents, **selected}.items():
            if not valid.any():
                break
            if k == parent or k in SECTIONS.get(key, ()) or key in SECTIONS.get(k, ()):
                continue
            if not np.any(valid & (power[k] > 0)):
                continue
            if k in parents:
                copied = np.abs(_frame_dot(x, y, size)) > .72 * np.sqrt(e * power[k])
                if parent == 'vocals':
                    # 伴奏中远弱于候选的同源录音更可能是人声漏出，不能据此挖掉和声。
                    copied &= power[k] >= .25 * e
                valid &= ~copied
            else:
                valid &= ~_candidate_conflicts(key, x, k, y, valid, agreement, power, size, sr)
        if key == 'acoustic-piano':
            valid = _piano_windows(valid, agreement, e, power[parent])
        if valid.any():
            if not valid.all():
                x = _mask_windows(x, valid, size, sr, inplace)
                power[key] = _frame_dot(x, x, size)
            selected[key] = x

    _resolve_sections(selected, power, size, sr, inplace)

    for parent in ('vocals', 'piano', 'guitar', 'bass'):
        keys = [k for k in selected if INSTRUMENTS[k][1] == parent]
        if not keys:
            continue
        # 子轨至少在一段中能解释父轨主体。展开和的平方，避免分配整曲大小的合轨。
        energy = sum(_window_dot(selected[k], selected[k], sr) for k in keys)
        for a, b in combinations(keys, 2):
            energy += 2 * _window_dot(selected[a], selected[b], sr)
        dot = sum(_window_dot(selected[k], parents[parent], sr) for k in keys)
        reference = _window_dot(parents[parent], parents[parent], sr)
        covered = (reference > 0) & (energy >= .45 * reference) & (energy > .001 * energy.max())
        covered &= dot >= .8 * np.sqrt(np.maximum(0., energy) * reference)
        if not covered.any():
            for k in keys:
                del selected[k]
    return {k: selected[k] for k in INSTRUMENTS if k in selected}


@torch.inference_mode()
def extract_candidates(x, model_dir, scratch, progress, *, vocals=False, drum_heads=True, reference=False):
    """分块估计；磁盘只暂存高于相对门限的候选，以免长曲占满统一内存。"""
    model, names = _load(Path(model_dir), vocals=vocals, drum_heads=drum_heads, reference=reference)
    title = '核对人声与混响' if reference else '区分主唱与和声' if vocals else '从伴奏识别配器'
    frames = x.shape[1]
    # 输出长度与 STFT 帧步长对齐，末块反射填充后再裁掉。
    hop = model.stft_kwargs['hop_length']
    block = min(768 * hop, ((frames + hop - 1) // hop) * hop)
    step = block // 2
    temp = {}
    fade = np.linspace(0, 1, step, dtype='f')
    for start in range(0, frames, step):
        stop = min(start + block, frames)
        piece = x[:, start:stop]
        length = piece.shape[1]
        if length < block:
            piece = torch.nn.functional.pad(piece, (0, block - length), mode='reflect')
        # 只有一个输出头时，模型省略声部维度。
        pred = model(piece[None])[0]
        if pred.ndim == 2:
            pred = pred[None]
        pred = pred[:, :, :length].numpy()
        if not np.isfinite(pred).all():
            raise ValueError('细分乐器模型输出异常。')
        # 以当前人声或伴奏的局部能量为准，避免主唱掩盖乐器过门。
        mixture = piece[:, :length].numpy()
        floor = np.maximum(1e-8 * min(2 * 44100, length), .0016 * _window_dot(mixture, mixture, 44100))
        # 单次敲击可能只有几十毫秒，按两秒平均容易漏掉整首歌唯一一次过门。
        hit = 4410
        hit_floor = np.maximum(1e-8 * hit, .0016 * _frame_dot(mixture, mixture, hit))
        for key, audio in zip(names, pred):
            if key not in temp:
                if not (_window_dot(audio, audio, 44100) >= floor).any():
                    if key not in DRUM_HEADS or not (_frame_dot(audio, audio, hit) >= hit_floor).any():
                        continue
                if shutil.disk_usage(scratch).free < frames * 8 + (256 << 20):
                    raise ValueError('细分乐器临时空间不足，请释放磁盘空间后重试。')
                temp[key] = np.memmap(Path(scratch) / (key + '.pcm'), mode='w+',
                                      dtype='f', shape=(2, frames))
                # 首个过门限的块没有上一块可交叉淡化，只消除边界跳变。
                if start:
                    edge = min(round(.005 * 44100), length)
                    audio[:, :edge] *= np.linspace(0, 1, edge, dtype='f')
            elif start:
                audio[:, :step] *= fade
            if stop < frames:
                audio[:, step:] *= fade[::-1]
            temp[key][:, start:stop] += audio
        del pred, audio
        progress(stop / frames, f'{title}　{stop/44100:.0f} / {frames/44100:.0f} 秒')
        if stop == frames:
            break
    return temp


def separate_instruments(x, parents, model_dir, scratch, progress, *, refinements=None):
    """x 只能是伴奏。人声另跑同一模型的两个专用输出头，不与器乐混合。"""
    temp = {}
    if np.any(x.numpy()):
        temp = extract_candidates(x, model_dir, scratch, lambda f, s: progress(30 + 32*f, s))
    drums = take_drum_guides(temp)
    groups = refine_groups(temp, parents)
    if refinements is not None:
        refinements.update(groups)
    selected = select(temp, parents, inplace=True)
    if 'vocals' in parents and np.any(parents['vocals']):
        voice = torch.from_numpy(parents['vocals'])
        singers = extract_candidates(voice, model_dir, scratch, lambda f, s: progress(62 + 8*f, s),
                                     vocals=True)
        selected.update(select(singers, parents, inplace=True))
    return {k: selected[k] for k in INSTRUMENTS if k in selected}, drums
