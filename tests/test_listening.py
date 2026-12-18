import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from listening import MAX_BYTES, load_listening


class ListeningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / '录音.wav'
        self.src.write_bytes(b'recording')
        self.path = Path(tmp.name) / '标注.json'
        self.first = dict(start=0, title='前奏', note='拨弦')
        self.data = dict(source_sha256=hashlib.sha256(self.src.read_bytes()).hexdigest(),
                         model='GPT-6.3 Astra', sections=[self.first])

    def load(self, **overrides):
        self.path.write_text(json.dumps(self.data | overrides), encoding='utf-8')
        return load_listening(self.src, self.path, 10)

    def test_defaults_and_annotations(self):
        self.assertEqual(self.load(), self.data | dict(tracks={}, mixes=[]))
        self.data.update(sections=[self.first, dict(start=3.5, title='主歌', note='加入鼓点')],
                         tracks={'acoustic-guitar': dict(at=0, note='疑似木吉他', uncertain=True)},
                         mixes=[dict(label='吉他与鼓', tracks=['acoustic-guitar', 'drums'])])
        self.assertEqual(self.load(), self.data)

    def test_source_and_model(self):
        for change in [dict(model='其他'), dict(source_sha256='A'*64), dict(source_sha256='0'*63)]:
            with self.assertRaises(ValueError):
                self.load(**change)
        self.src.write_bytes(b'other version')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.load()

    def test_sections(self):
        for sections in [[], [dict(self.first, start=1)], [dict(self.first, title=' ')],
                         [dict(self.first, note=None)], [self.first, self.first],
                         [self.first, dict(self.first, start=4), dict(self.first, start=3)]]:
            with self.assertRaises(ValueError):
                self.load(sections=sections)
        for t in [False, -1, 10, '1', float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                self.load(sections=[self.first, dict(self.first, start=t)])
            with self.assertRaises(ValueError):
                self.load(tracks={'bass': dict(note='低音', at=t)})

    def test_tracks_and_mixes(self):
        for track in [{}, dict(note=' '), dict(note='低音', uncertain=1), dict(note='低音', file='x')]:
            with self.assertRaises(ValueError):
                self.load(tracks={'bass': track})
        for ids in [[], 'bass', ['bass', 'bass'], ['../x'], [{}]]:
            with self.assertRaises(ValueError):
                self.load(mixes=[dict(label='组合', tracks=ids)])
        with self.assertRaises(ValueError):
            self.load(html='<b>')

    def test_file_checks(self):
        self.path.symlink_to(self.src)
        with self.assertRaisesRegex(ValueError, '符号链接'):
            load_listening(self.src, self.path, 10)
        self.path.unlink()
        for raw, error in [(b'?' * (MAX_BYTES + 1), 'MiB'), (b'{', 'JSON'), (b'9' * 5000, 'JSON'),
                           (b'{"tracks":{}, "tracks":{}}', '重复')]:
            self.path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, error):
                load_listening(self.src, self.path, 10)
