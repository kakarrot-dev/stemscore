"""在转谱前，以录音证据决定每个乐器组需要保留的演奏声部。"""
import numpy as np

from instruments import INSTRUMENTS, SECTIONS, _frame_dot
from timbre import family_evidence
from drums import GUIDE_GROUPS


def _coverage(candidate, group, sr):
    """以持续时间衡量覆盖，避免把一次很响的短独奏当作整组的音色。"""
    def energy(audio):
        return _frame_dot(audio, audio, max(1, round(.1 * sr)))

    parent = energy(group)
    active = parent > max(1e-10, .0025 * parent.max(initial=0))
    support = energy(candidate) > .05 * parent
    return float(np.count_nonzero(active & support)) / max(1, active.sum().item())


def _comparison_group(key):
    # 「其他伴奏」是回混余量，不能把音色不同的长笛和合成器当作互斥候选。
    parent = INSTRUMENTS[key][1]
    if parent != 'other':
        return parent
    # select 已将合奏和成员分配到互斥片段，不再以音色相近为由丢掉其中一段。
    if key in SECTIONS:
        return key + '-ensemble'
    return next((section for section, members in SECTIONS.items() if key in members), key)


def plan_tracks(parts, candidates, signals, labels, sr):
    """返回需独立转谱的录音、按文件顺序排列的计划、含未采纳候选的证据。"""
    groups, evidence = {}, {}
    for key, audio in candidates.items():
        groups.setdefault(_comparison_group(key), {})[key] = audio
    for group in groups.values():
        evidence.update(family_evidence(group, sr))

    children = {}
    for key, entry in evidence.items():
        family = INSTRUMENTS[key][1]
        entry['family'] = family
        entry['coverage'] = _coverage(candidates[key], parts[family], sr)
        # 余量中孤立的一个筛选窗不足以确认新乐器，仍能在完整录音里听到。
        if family == 'other' and entry['activeSeconds'] <= .2:
            entry.update(independent=False, reason='其他伴奏中仅有短促片段，音色待核')
        if entry['independent']:
            children.setdefault(family, []).append(key)

    plan = []
    for key, label in labels.items():
        if key in GUIDE_GROUPS:
            active = signals['drums']['active']
            plan.append(dict(id=key, label=label, family='drums', role='drum',
                             status='family' if active else 'inactive', reason='从鼓组按鼓件细分'))
            continue
        active = signals[key]['active']
        accepted = children.get(key, [])
        track = dict(id=key, label=label, family=key, role='part', status='family',
                     reason='保留连续的整组录音，未确认多个独立声部')
        if key == 'drums' and active:
            track.update(label='架子鼓', reason='完整鼓组，展开可单听各鼓件')
        elif len(accepted) > 1 or (key == 'other' and accepted):
            track.update(role='group', label=label + '合轨', reason='已细分独立演奏，合轨用于录音对照和核对遗漏')
        elif accepted:
            primary = accepted[0]
            item = evidence[primary]
            if len(groups[key]) > 1:
                track.update(reason='同组音色缺少独立演奏证据，合并交替片段以保留连贯的起音和余音')
                if key == 'piano':
                    track['label'] = '键盘'
            elif primary == 'acoustic-piano':
                # 与基础钢琴是同一音色。只覆盖几句也不足以另建一条钢琴轨。
                track.update(reason='只确认一种钢琴音色，保留整段录音和延音')
            elif item['coverage'] == 1 and key in ('guitar', 'piano'):
                title, _, program = INSTRUMENTS[primary]
                track.update(label=title,
                             program=program, reason='一种音色覆盖本组全部活跃片段，沿用连续录音')
            elif key in ('guitar', 'piano'):
                # 明确但短暂的独奏不能为整组命名。保留独奏，合轨只补其他片段。
                track.update(role='group', label=label + '合轨', reason='仅部分片段可确定音色，另保留完整录音')
            elif key == 'bass':
                track.update(reason='低音未证实有第二件独立乐器，按整条低音线转谱')
            elif key == 'vocals':
                track.update(reason='未确认独立和声，保留完整人声')
        elif not active:
            track.update(role='reference', status='inactive', reason='信号较弱，仅保留回混录音')
        elif key == 'other':
            track.update(role='reference', status='uncertain', reason='其余伴奏、混响与分离余量，未确认独立乐器')
        plan.append(track)

    split_groups = {t['id'] for t in plan if t['role'] == 'group'}
    retained = {}
    for key, audio in candidates.items():
        item = evidence[key]
        family = item['family']
        own = item['independent'] and family in split_groups
        item['assignedTo'] = key if own else family
        if own:
            retained[key] = audio
            label = '钢琴' if key == 'acoustic-piano' else INSTRUMENTS[key][0]
            plan.append(dict(id=key, label=label, family=family, role='part',
                             status='confirmed', reason=item['reason']))
    return retained, plan, evidence
