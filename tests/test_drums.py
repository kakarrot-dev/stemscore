"""用已知录音核对鼓件的分配、串音和跨块衰减。"""
import unittest

import numpy as np

from drums import _protect_ring, split_kit


SR = 44100


def hit(hz, start=1.45, decay=12, length=256*512+7):
    t = np.maximum(np.arange(length)/SR - start, 0.)
    # 左右反相，合并为单声道判断会丢失鼓点。
    y = np.sin(2*np.pi*hz*t) * np.exp(-decay*t)
    return (np.array([[.3], [-.3]])*y).astype('f')


def gain(audio, source):
    return np.vdot(audio, source) / np.vdot(source, source)


class KitTests(unittest.TestCase):
    def test_simultaneous_hits_and_tail_across_block_boundary(self):
        sources = dict(kick=hit(52), snare=hit(1250), toms=hit(219, decay=5),
                       hats=.4*hit(9550), percussion=hit(642))
        x = sum(sources.values())
        original = x.copy()
        # 宽泛打击乐头复制整组，不得把其他鼓件复制进余量。
        estimates = dict(sources, percussion=x, congas=sources['percussion'])
        parts = split_kit(x, estimates=estimates)
        self.assertEqual(list(parts), list(sources))
        np.testing.assert_array_equal(x, original)
        np.testing.assert_allclose(sum(parts.values()), x, atol=2e-7)
        for key, y in parts.items():
            self.assertEqual((y.shape, y.dtype), (x.shape, x.dtype))
            np.testing.assert_allclose(y[0], -y[1], atol=1e-7)
            for name, source in sources.items():
                self.assertAlmostEqual(gain(y, source), float(name == key), delta=.04)
        for i in (128*512, round(1.8*SR), round(2.1*SR)):
            region = slice(i-512, i+512)
            self.assertGreater(gain(parts['toms'][:, region], sources['toms'][:, region]), .95)

    def test_weak_copies_do_not_create_toms_or_steal_the_snare(self):
        kick, snare = hit(57, .3), hit(210, .9) + .4*hit(3100, .9)
        bell = hit(8700, 1.7)
        x = kick + snare + bell
        parts = split_kit(x, estimates=dict(kick=kick, snare=snare, toms=.45*kick + .65*snare,
                                           hats=.15*bell, tambourine=bell))
        self.assertEqual(set(parts), {'kick', 'snare', 'percussion'})
        self.assertGreater(gain(parts['snare'], snare), .98)
        self.assertGreater(gain(parts['percussion'], bell), .98)
        np.testing.assert_allclose(sum(parts.values()), x, atol=2e-7)

    def test_missing_wrong_band_or_inverted_guides_keep_the_whole_kit(self):
        x = hit(60)
        for guides in ({}, {'percussion': x}, {'hats': np.roll(x, 44, axis=1)},
                       {'kick': -x}, {'kick': .02*x}, {'kick': hit(60, .05)},
                       {'kick': x, 'toms': x}):
            with self.subTest(keys=list(guides)):
                self.assertFalse(split_kit(x, estimates=guides))
        self.assertFalse(split_kit(np.zeros_like(x), estimates={'kick': x}))

    def test_unclaimed_sound_and_extra_guide_stay_out_of_named_tracks(self):
        kick = hit(58, .1)
        rest = hit(1000, .65)
        x = kick + rest
        guides = dict(kick=2*kick, hats=hit(9600, 1.5), snare=-rest)
        parts = split_kit(x, estimates=guides)
        self.assertEqual(set(parts), {'kick', 'percussion'})
        np.testing.assert_allclose(parts['kick'], kick, atol=3e-4)
        tail = slice(round(.62*SR), round(.69*SR))
        self.assertGreater(gain(parts['kick'][:, tail], kick[:, tail]), .95)
        np.testing.assert_allclose(parts['percussion'], rest, atol=3e-4)
        np.testing.assert_allclose(sum(parts.values()), x, atol=2e-7)

    def test_ring_cannot_bridge_silence_or_a_changed_instrument(self):
        size = SR//50
        ring = hit(100, 0., decay=5, length=8*size)
        hole = slice(2*size, 6*size)
        other = hit(3000, 0., decay=5, length=8*size)
        for silence in (True, False):
            out = ring.copy()
            out[:, hole] = 0.
            rest = ring - out
            guide = ring.copy()
            if silence:
                rest[:, 3*size:4*size] = 0.
            else:
                guide[:, 3*size:4*size] = other[:, 3*size:4*size]
            before = rest.copy()
            _protect_ring(rest, out, guide, SR)
            self.assertFalse(out[:, hole].any())
            np.testing.assert_array_equal(rest, before)

    def test_empty_and_invalid_inputs(self):
        x = hit(60, 0., length=319)
        self.assertFalse(split_kit(x[:, :0], estimates={'kick': x[:, :0]}))
        self.assertFalse(split_kit(x, estimates={'kick': x}))
        for audio, sr, guide in ((x[0], SR, x), (x, 0, x), (x, SR, x[:, :-1]),
                                 (x, SR, x*np.nan), (x*np.nan, SR, x)):
            with self.assertRaises(ValueError):
                split_kit(audio, sr, estimates={'kick': guide})
