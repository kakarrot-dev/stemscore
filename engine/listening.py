"""加载与原曲文件匹配的 GPT 听辨标注。"""
import json
import re

from models import verified


MAX_BYTES = 1 << 20


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('听辨标注含重复字段或声部。')
    return obj


def _text(value):
    return isinstance(value, str) and value.strip() and not re.search(r'[\ud800-\udfff]', value)


def _identifier(value):
    return isinstance(value, str) and re.fullmatch('[a-z][a-z0-9-]*', value)


def load_listening(src, path, duration):
    """仅校验声部标识格式，组合实际可用的声部由分轨完成后确定。"""
    if path.is_symlink() or not path.is_file():
        raise ValueError('听辨标注必须为本地普通文件，不能使用符号链接。')
    try:
        with path.open('rb') as stream:
            raw = stream.read(MAX_BYTES + 1)
    except OSError as exc:
        raise ValueError('无法读取听辨标注文件。') from exc
    if len(raw) > MAX_BYTES:
        raise ValueError('听辨标注不能超过 1 MiB。')
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError) as exc:
        raise ValueError('听辨标注必须是有效的 UTF-8 JSON，字段不能重复。') from exc

    if not isinstance(data, dict) or data.keys() - {'source_sha256', 'model', 'sections', 'tracks', 'mixes'}:
        raise ValueError('听辨标注格式或字段无效。')
    if data.get('model') != 'GPT-6.3 Astra':
        raise ValueError('听辨模型应为 GPT-6.3 Astra。')
    digest = data.get('source_sha256')
    if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest):
        raise ValueError('请提供原曲完整的小写 SHA-256。')
    try:
        matches = verified(src, digest)
    except OSError as exc:
        raise ValueError('无法读取原曲文件进行校验。') from exc
    if not matches:
        raise ValueError('听辨标注与原曲文件不匹配，请检查录音版本。')

    def valid_time(value):
        return type(value) in (int, float) and 0 <= value < duration

    sections = data.get('sections')
    if not isinstance(sections, list) or not sections:
        raise ValueError('听辨标注至少需要一个段落。')
    previous = None
    for section in sections:
        if (not isinstance(section, dict) or section.keys() != {'start', 'title', 'note'}
                or not _text(section['title']) or not _text(section['note'])):
            raise ValueError('听辨段落须包含起点、标题和说明。')
        start = section['start']
        if not valid_time(start) or (start != 0 if previous is None else start <= previous):
            raise ValueError('段落起点须从零秒严格递增，且小于原曲时长。')
        previous = start

    tracks = data.setdefault('tracks', {})
    if not isinstance(tracks, dict):
        raise ValueError('声部标注必须按标识组织。')
    for key, track in tracks.items():
        if (not _identifier(key) or not isinstance(track, dict) or track.keys() - {'note', 'at', 'uncertain'}
                or not _text(track.get('note')) or not isinstance(track.get('uncertain', False), bool)
                or ('at' in track and not valid_time(track['at']))):
            raise ValueError('声部标识、说明、时间或存疑标记无效。')

    mixes = data.setdefault('mixes', [])
    if not isinstance(mixes, list):
        raise ValueError('试听组合必须为列表。')
    for mix in mixes:
        if not isinstance(mix, dict) or mix.keys() != {'label', 'tracks'} or not _text(mix['label']):
            raise ValueError('试听组合须包含名称和声部列表。')
        ids = mix['tracks']
        if (not isinstance(ids, list) or not ids or not all(map(_identifier, ids))
                or len(ids) != len(set(ids))):
            raise ValueError('试听组合须引用有效且不重复的声部或分组标识。')
    return data
