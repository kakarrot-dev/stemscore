"""自制小型 SoundFont 验证试听页实际使用的键区和嵌入音频。"""
import base64
import io
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import soundfile as sf

from samples import build_bank


def _chunk(kind, body):
    return struct.pack('<4sI', kind, len(body)) + body + bytes(len(body) % 2)


def _zones(prefix, groups):
    bags, gens = [], []
    for group in groups + [[(0, 0)]]:
        bags.append(struct.pack('<HH', len(gens), 0))
        gens.extend(struct.pack('<Hh', op, value) for op, value in group)
    return _chunk(prefix+b'bag', b''.join(bags)) + _chunk(prefix+b'gen', b''.join(gens))


def _font(samples):
    phdr = b''.join(struct.pack('<20sHHH12x', name, 0, bank, bag)
                    for name, bank, bag in [(b'Piano', 0, 0), (b'Kit', 128, 2), (b'EOP', 0, 3)])
    inst = b''.join(struct.pack('<20sH', name, bag)
                    for name, bag in [(b'Piano', 0), (b'Kit', 7), (b'EOI', 9)])
    headers = []
    for i in range(len(samples)):
        start = samples.shape[1]*i
        headers.append(struct.pack('<20sIIIIIBbHH', b'sample', start, start+800,
                                   start+80, start+720, 8000, 60, -3, 0, 1))
    headers.append(bytes(46))
    presets = [[(52, 5)], [(43, 60+71*256), (41, 0)], [(41, 1)]]
    soft = [(43, 59+61*256), (44, 3+80*256)]
    instruments = [
        [(0, 16), (52, 2), (54, 1)],
        soft + [(17, 500), (53, 1)],
        soft + [(17, -500), (53, 0)],
        soft + [(17, -500), (48, 100), (53, 0)],
        [(43, 59+61*256), (44, 81+127*256), (51, 1), (58, 62), (53, 2)],
        [(43, 59+61*256), (44, 81+127*256), (51, 1), (52, 5), (58, 62), (53, 2)],
        [(43, 62+71*256), (44, 3+127*256), (53, 3)],
        [(43, 36+36*256), (58, 36), (53, 3)],
        [(43, 54+54*256), (58, 54), (53, 4)],
    ]
    tables = (_chunk(b'phdr', phdr) + _zones(b'p', presets) + _chunk(b'inst', inst)
              + _zones(b'i', instruments) + _chunk(b'shdr', b''.join(headers)))
    sdta = _chunk(b'LIST', b'sdta' + _chunk(b'smpl', samples.tobytes()))
    return _chunk(b'RIFF', b'sfbk' + _chunk(b'JUNK', b'odd') + sdta + _chunk(b'LIST', b'pdta' + tables))


class SampleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'fixture.sf2'
        self.pcm = np.random.default_rng(1).integers(-16000, 16000, (5, 850), dtype='<i2')
        self.path.write_bytes(_font(self.pcm))

    def test_velocity_stereo_tuning_and_shared_audio(self):
        notes = [[0, .4, 60, 70]]
        bank = build_bank(self.path, [dict(id='piano', notes=notes),
                                     dict(id='acoustic-piano', program=0, notes=notes),
                                     dict(id='empty', program=0, notes=[]),
                                     dict(id='unknown', program=99, notes=notes)])
        self.assertEqual(set(bank['zones']), {'piano', 'acoustic-piano'})
        self.assertEqual(bank['zones']['piano'], bank['zones']['acoustic-piano'])
        self.assertEqual(len(bank['audio']), 2)
        soft, loud, layer = bank['zones']['piano']
        self.assertEqual((soft['lo'], soft['hi'], soft['vhi'], loud['vlo']), (60, 61, 80, 81))
        self.assertAlmostEqual(soft['root'], 59.96)
        self.assertAlmostEqual(loud['root'], 60.96)
        self.assertEqual(loud['sample'], layer['sample'])
        self.assertAlmostEqual(layer['root'], 60.93)
        peak = np.max(np.abs(self.pcm[2, 16:800]))/32768
        self.assertLessEqual(peak*(loud['gain']+layer['gain']), .43)
        self.assertEqual(soft['pan'], 0.)
        self.assertEqual((soft['loopStart'], soft['loopEnd']), (64/8000, 704/8000))
        encoded = base64.b64decode(bank['audio'][soft['sample']], validate=True)
        self.assertTrue(encoded.startswith(b'fLaC'))
        pcm, rate = sf.read(io.BytesIO(encoded), dtype='int16')
        self.assertEqual(rate, 8000)
        np.testing.assert_array_equal(pcm, self.pcm[:2, 16:800].T)
        self.assertGreater(soft['gain'], 0)
        self.assertLessEqual(np.max(np.abs(pcm))*soft['gain']/32768, .43)

    def test_editable_drums_have_their_own_bank_and_no_loop(self):
        bank = build_bank(self.path, [dict(id='kick', notes=[[0, .08, 36, 80]])])
        self.assertEqual(len(bank['audio']), 2)
        kick, tambourine = bank['zones']['kick']
        self.assertEqual((kick['lo'], tambourine['lo']), (36, 54))
        self.assertAlmostEqual(kick['root'], 36.03)
        self.assertEqual((kick['loopStart'], kick['loopEnd']), (0., 0.))

    def test_note_outside_the_preset_uses_nearest_key(self):
        bank = build_bank(self.path, [dict(id='piano', notes=[[0, .25, 78, 1]])])
        self.assertEqual(len(bank['audio']), 1)
        zone, = bank['zones']['piano']
        self.assertEqual((zone['hi'], zone['vlo']), (71, 1))

    def test_corrupt_riff_is_rejected(self):
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'SoundFont'):
            build_bank(self.path, [])
