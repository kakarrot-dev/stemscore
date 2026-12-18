from pathlib import Path
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf

import split
import score_project
import study


class PipelineTests(unittest.TestCase):
    def test_activity_uses_stereo_power_exact_sections_and_final_samples(self):
        sr = split.SR
        y = np.zeros((2, sr // 2 + 3), dtype='f')
        y[:, :sr//10] = [[.1], [-.1]]
        y[0, -3:] = .5
        levels = split.activity(y, [{'start': 0}, {'start': .1}, {'start': .5}])
        self.assertEqual(levels['step'], .25)
        self.assertEqual(levels['db'], [-24., -120., -9.])
        self.assertEqual(levels['sections'], [-20., -120., -9.])
        self.assertEqual(split.activity(y*.5, None)['db'], [-30., -120., -15.1])

    def test_listening_sidecar_only_for_matching_recording(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            path = folder / '练习.wav'
            tone = .1*np.sin(np.arange(split.SR)*.05)
            sf.write(path, tone, split.SR)
            mark = dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        model='GPT-6.3 Astra', sections=[dict(start=0, title='前奏', note='听</script>音色')])
            sidecar = folder / '练习.wav.听辨.json'
            sidecar.write_text(json.dumps(mark), encoding='utf-8')
            parts = {k: np.zeros((2, split.SR), dtype='float32') for k in split.BASE}
            parts['vocals'][:] = tone
            with patch('split.separate', return_value=parts):
                split.main(path, folder)
            dest = folder / '练习 · 器乐分轨'
            page = (dest/'分轨试听.html').read_text()
            raw = page.split('const data=', 1)[1].split(';\n', 1)[0]
            self.assertNotIn('</script>', raw)
            meta = json.loads(raw)
            self.assertEqual(meta['listening']['sections'], mark['sections'])
            self.assertEqual([t['id'] for t in meta['tracks']], ['vocals'])
            wrong = folder / '另一个版本.json'
            wrong.write_text(json.dumps(mark | {'source_sha256': '0'*64}), encoding='utf-8')
            with patch('split.separate') as separate, self.assertRaisesRegex(ValueError, '不匹配'):
                split.main(path, folder, listening_path=wrong)
            separate.assert_not_called()

    def test_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sf.write(folder / 'zero.wav', np.zeros(44100), 44100)
            with self.assertRaisesRegex(ValueError, '没有可用'):
                split.read(folder / 'zero.wav', folder)

    def test_project_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = dict(title='A & B', cues=[[0, 'A']], analysis={'chords': [
                {'start': .1, 'end': .6, 'name': 'C7'}]}, tracks=[dict(
                id='piano', label='钢琴', family='键盘', file='piano.flac', detail='练习',
                notes=[[.1, .25, 64, 80], [.5, .1, 68, 80]])])
            path = folder / 'study.json'
            path.write_text(json.dumps(data))
            sf.write(folder / 'piano.flac', np.sin(np.arange(44100)*.1)*.4, 44100)
            study.build(folder, folder / 'preview')
            page = (folder / 'preview' / '分轨试听.html').read_text()
            self.assertIn('A &amp; B', page)
            self.assertIn('C7', page)
            self.assertIn('"mid": 66', page)
            self.assertIn('chordAt(now)', page)
            self.assertNotIn('now/beat+4', page)
            with self.assertRaises(FileExistsError):
                study.build(folder, folder / 'preview')
            data['tracks'][0]['file'] = '../piano.flac'
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                study.build(folder, folder / 'preview2')

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'A & B.wav'
            t = np.arange(2*44100)/44100
            sf.write(path, .35*np.sin(t*2*np.pi*220), 44100)
            with contextlib.redirect_stdout(io.StringIO()):
                split.main(path, folder)
            dest = folder / 'A & B · 器乐分轨'
            self.assertEqual({p.suffix for p in dest.iterdir()}, {'.flac', '.html'})
            page = (dest / '分轨试听.html').read_text()
            self.assertIn('A &amp; B', page)
            # 只检查模板。FLAC 和波形的 Base64 可能恰好含有 BPM 等短串。
            head, payload = page.split('const data=', 1)
            raw, script = payload.split(';\n', 1)
            template = head + script.split('const encoded=', 1)[0]
            for unused in ('MIDI', '校谱', '重建', 'BPM'):
                self.assertNotIn(unused, template)
            self.assertNotIn('__SOUNDS__', page)
            meta = json.loads(raw)
            self.assertNotIn('analysis', meta)
            self.assertTrue(meta['tracks'])
            self.assertEqual(len(meta['tracks']), len({t['id'] for t in meta['tracks']}))
            tracks = {t['id']: sf.read(dest / t['file'])[0] for t in meta['tracks']}
            expected = sf.read(path)[0][:, None] * meta['gain']
            np.testing.assert_allclose(sum(tracks.values()), np.tile(expected, (1, 2)), atol=1e-6)
            if meta['backing']:
                tracks.pop('vocals', None)
                backing = sf.read(dest / '伴奏.flac')[0]
                np.testing.assert_allclose(sum(tracks.values()), backing, atol=1e-6)

    def test_score_project_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            t = np.arange(2*44100)/44100
            path = folder / 'A & B.wav'
            sf.write(path, .35*np.sin(t*2*np.pi*220), 44100)
            with contextlib.redirect_stdout(io.StringIO()):
                split.main(path, folder, writer=score_project.write)
            dest = folder / 'A & B · 器乐分轨'
            result = (dest / '分轨试听.html').read_text()
            self.assertIn('A &amp; B', result)
            self.assertNotIn('__SOUNDS__', result)
            meta = json.loads(result.split('const data=',1)[1].split(';\n',1)[0])
            self.assertEqual(len(meta['tracks']), 9)
            self.assertEqual(meta['tracks'][5]['id'], 'vocals')
            self.assertEqual(meta['backing']['file'], '伴奏.flac')
            backing = sf.info(dest / meta['backing']['file'])
            self.assertEqual((backing.frames, backing.channels, backing.samplerate, backing.subtype),
                             (len(t), 2, 44100, 'PCM_24'))
            self.assertNotIn('__SAMPLES__', result)
            self.assertNotIn('__PLAYER_SAMPLER__', result)
            self.assertEqual((dest / '估算音符.mid').read_bytes()[:4], b'MThd')
            self.assertIn('analysis', json.loads((dest / '解析.json').read_text()))
            ys = [sf.read(dest / track['file'])[0] for track in meta['tracks']]
            expected = sf.read(path)[0] * meta['gain']
            for ch in (0, 1):
                np.testing.assert_allclose(sum(ys[:6])[:,ch], expected, atol=1e-6)
            np.testing.assert_allclose(sum(ys[6:]), ys[3], atol=5e-7)
