from pathlib import Path
import contextlib
import io
import json
import tempfile
import unittest
import numpy as np
import soundfile as sf

import split
import study


class PipelineTests(unittest.TestCase):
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
            t = np.arange(2*44100)/44100
            path = folder / 'A & B.wav'
            sf.write(path, .35*np.sin(t*2*np.pi*220), 44100)
            with contextlib.redirect_stdout(io.StringIO()):
                split.main(path, folder)
            dest = folder / 'A & B · 器乐分轨'
            result = (dest / '分轨试听.html').read_text()
            self.assertIn('A &amp; B', result)
            self.assertNotIn('__SOUNDS__', result)
            meta = json.loads(result.split('const data=',1)[1].split(';\n',1)[0])
            self.assertEqual(len(meta['tracks']), 9)
            self.assertEqual(meta['tracks'][5]['id'], 'vocals')
            self.assertEqual((dest / '估算音符.mid').read_bytes()[:4], b'MThd')
            self.assertIn('analysis', json.loads((dest / '解析.json').read_text()))
            ys = [sf.read(dest / track['file'])[0] for track in meta['tracks']]
            expected = sf.read(path)[0] * meta['gain']
            for ch in (0, 1):
                np.testing.assert_allclose(sum(ys[:6])[:,ch], expected, atol=1e-6)
            np.testing.assert_allclose(sum(ys[6:]), ys[3], atol=5e-7)
