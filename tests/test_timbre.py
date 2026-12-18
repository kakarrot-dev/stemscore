"""用已知录音验证同族声部的独立性，输入中没有 MIDI 或乐器先验。"""
import json
import unittest

import numpy as np

from timbre import family_evidence, window_similarity


SR = 8000


def tone(hz, duration, harmonics=(1., .12), decay=0.):
    t = np.arange(round(SR*duration))/SR
    x = sum(v*np.sin(2*np.pi*hz*k*t) for k, v in enumerate(harmonics, 1))
    return np.tile(.18 * x * np.exp(-decay*t), (2, 1)).astype('f')


class TimbralEvidenceTests(unittest.TestCase):
    def test_short_lag_check_handles_polarity_partial_windows_and_real_timbre(self):
        a = tone(220, 3.7)
        a[1] *= -1
        frames = np.arange(19)
        for lag in (-8, 8):
            copy = -.3 * np.roll(a, lag, axis=1)
            affinity, peak = window_similarity(a, copy, frames, SR//5, SR)
            self.assertTrue((affinity > .99).all())
            self.assertTrue((peak > .975).all())
        second = tone(220, 3.7, (1., .85))
        second[1] *= -1
        affinity, peak = window_similarity(a, second, frames, SR//5, SR)
        self.assertTrue((affinity < .94).all())
        self.assertTrue((peak < .94).all())

    def test_lag_check_does_not_wrap_between_ends_of_a_window(self):
        start = np.zeros((2, SR//5), 'f')
        start[:, 0] = .2
        end = start[:, ::-1]
        _, peak = window_similarity(start, end, np.array([0]), SR//5, SR)
        self.assertLess(peak[0], 1.e-6)

    def test_fragments_of_one_changing_melody_do_not_form_new_instruments(self):
        song = np.concatenate([tone(hz, 1.2, decay=1.) for hz in (220, 330, 247)], axis=1)
        switches = (np.arange(song.shape[1]) // (SR//5)) % 3 == 1
        song[1] *= -1  # 不可用左右声道平均值判定活动
        a, b = song.copy(), song.copy()
        a[:, switches] = 0
        b[:, ~switches] = 0
        tracks = {'A': a, 'B': b*.25}
        evidence = family_evidence(tracks, SR)
        self.assertTrue(evidence['A']['independent'])
        self.assertFalse(evidence['B']['independent'])
        self.assertEqual(evidence['B']['simultaneousSeconds'], 0.)
        self.assertEqual(evidence['B']['handoffs'], 12)
        self.assertGreater(evidence['B']['handoffSimilarity'], .98)
        self.assertEqual(family_evidence(dict(reversed(tracks.items())), SR), evidence)
        np.testing.assert_array_equal(a+b, song)
        json.dumps(evidence, ensure_ascii=False, allow_nan=False)

    def test_two_active_melodies_of_the_same_timbre_and_a_quiet_copy(self):
        a, b = tone(220, 3.), tone(330, 3.)
        b[:, :2*SR] = 0.
        copy = -.1*b
        copy[1] = 0.  # 仅声像、电平和极性改变
        evidence = family_evidence({'part1': a, 'part2': b, 'copy': copy}, SR)
        self.assertTrue(evidence['part1']['independent'])
        self.assertTrue(evidence['part2']['independent'])
        self.assertEqual(evidence['part2']['distinctSeconds'], 1.)
        self.assertFalse(evidence['copy']['independent'])
        self.assertEqual(evidence['copy']['comparedTo'], 'part2')

    def test_delayed_copy_and_independent_harmony(self):
        a = np.concatenate([tone(hz, .4) for hz in (220, 330, 290, 380)], axis=1)
        delayed = np.pad(.3 * a[:, :-SR//10], ((0, 0), (SR//10, 0)))
        harmony = np.concatenate([tone(hz, .4) for hz in (220, 410, 290, 450)], axis=1)
        self.assertFalse(family_evidence({'source': a, 'echo': delayed}, SR)['echo']['independent'])
        evidence = family_evidence({'source': a, 'harmony': harmony}, SR)
        self.assertTrue(all(v['independent'] for v in evidence.values()))

    def test_clear_short_solo_and_same_timbre_in_another_register(self):
        first = tone(220, 4.)
        first[:, 2*SR:] = 0
        other = tone(440, 4.)
        other[:, :-SR//2] = 0
        # 同一谐波包络升高八度，不能仅凭音区改变确认换乐器。
        parts = {'long': first, 'brief': other}
        self.assertFalse(family_evidence(parts, SR)['brief']['independent'])
        solo = .035*tone(440, .5, (1., .72, .37), decay=2.)
        parts['brief'][:, -SR//2:] = solo
        evidence = family_evidence(parts, SR)
        self.assertTrue(evidence['brief']['independent'])
        self.assertEqual(evidence['brief']['activeSeconds'], .5)
        self.assertGreater(evidence['brief']['timbreDistance'], .3)
        self.assertTrue(family_evidence({'only': solo}, SR)['only']['independent'])

    def test_independent_unison_needs_distinct_sound(self):
        one = tone(220, 2.)
        two = tone(220, 2., (1., .82, .64, .53))
        evidence = family_evidence({'one': one, 'two': two}, SR)
        self.assertTrue(all(e['independent'] for e in evidence.values()))
        self.assertFalse(family_evidence({'one': one, 'two': one*.8}, SR)['two']['independent'])

    def test_pan_only_supports_a_consistent_timbre_difference(self):
        a, b = tone(220, 4.), tone(220, 4., (1., .325))
        a[:, 2*SR:] = 0
        b[:, :3*SR] = 0
        b[0] *= .2
        parts = {'first': a, 'second': b}
        self.assertTrue(family_evidence(parts, SR)['second']['independent'])
        # 右侧音色有 30% 时间在左侧，不能继续用声像支持微弱音色差异。
        b[:, -3*SR//10:] = b[::-1, -3*SR//10:]
        self.assertFalse(family_evidence(parts, SR)['second']['independent'])
        b[:, 3*SR:] = tone(220, 1.)
        b[0] *= .2
        self.assertFalse(family_evidence(parts, SR)['second']['independent'])

    def test_phrases_must_support_the_same_timbre(self):
        a, b = tone(220, 8.), tone(220, 8., (1., .5))
        a[:, 4*SR:] = 0
        b[:, :4*SR] = 0
        b[:, 6*SR:7*SR] = 0
        parts = {'first': a, 'second': b}
        evidence = family_evidence(parts, SR)
        self.assertEqual(evidence['second']['phrases'], 2)
        self.assertTrue(evidence['second']['independent'])
        b[:, 7*SR:] = tone(220, 1., (1., .2, .95, .9))
        self.assertFalse(family_evidence(parts, SR)['second']['independent'])

    def test_silence_glitches_and_incomplete_frames(self):
        self.assertEqual(family_evidence({}, SR), {})
        silent = np.zeros((2, 2*SR+50), dtype='f')
        click = silent.copy()
        click[:, SR+140] = .9
        weak = tone(440, 2.)*.000001
        noise = np.random.default_rng(7).normal(0, .2, silent.shape)
        for audio in (silent, silent+.1, noise, click, weak, silent[:, :0], click[:, SR:SR+200]):
            with self.subTest(frames=audio.shape[-1]):
                result = family_evidence({'single': audio}, SR)
                self.assertFalse(result['single']['independent'])
                json.dumps(result, allow_nan=False)
        base = tone(523, 2.)
        result = family_evidence({'single': base[:, :-16]}, SR)
        self.assertTrue(result['single']['independent'])
        self.assertEqual(result['single']['activeSeconds'], 1.998)

    def test_invalid_input(self):
        base = tone(330, .6)
        for invalid in (base[:1], base[0], base[:, :-1], np.full_like(base, np.nan)):
            with self.assertRaises(ValueError):
                family_evidence({'a': base, 'b': invalid}, SR)
        with self.assertRaises(ValueError):
            family_evidence({'a': base}, 0)
