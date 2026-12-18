"""伴奏试听只使用录音，清理后不改变原六轨。"""
import unittest

import numpy as np

from accompaniment import clean_accompaniment, partition_stem, stem_corrections


STEMS = ('guitar', 'piano', 'bass', 'drums', 'other')


def empty_tracks(n):
    return {key: np.zeros((2, n), dtype='f') for key in STEMS}


class AccompanimentTests(unittest.TestCase):
    def test_excess_in_one_band_or_channel_cannot_cancel_a_deficit_elsewhere(self):
        sr = 44100
        t = np.arange(2*sr)/sr
        x, y = (np.sin(2*np.pi*f*t).astype('f')*.1 for f in (220, 440))
        for a, b in [(np.tile(x, (2, 1)), np.tile(y, (2, 1))),
                     (np.stack([x, 0*x]), np.stack([0*x, x]))]:
            # 两个分量的误差在全带点积上恰好抵消。
            raw = (.5*a + (1+np.sqrt(2))/2*b).astype('f')
            children, rest = partition_stem(a+b, {'organ': raw}, sr, sustain=False)
            self.assertGreaterEqual((rest*b).sum()/(b*b).sum(), -.001)
            self.assertGreater((children['organ']*b).sum()/(b*b).sum(), .8)
            np.testing.assert_allclose(children['organ']+rest, a+b, atol=1e-7)

    def test_correction_final_block_can_be_smaller_than_the_context(self):
        for n in (19, 125*512+1, 126*512, 127*512, 128*512, 128*512+3):
            with self.subTest(n=n):
                voice = np.tile(np.sin(np.arange(n)*.07), (2, 1)).astype('f')
                corrections = stem_corrections({'guitar': voice*.1}, voice, voice, ['guitar'])
                self.assertEqual(corrections['guitar'].shape, voice.shape)
                self.assertTrue(np.isfinite(corrections['guitar']).all())

    def test_reference_must_confirm_singing_before_reducing_leaks(self):
        sr = 44100
        t = np.arange(2*sr)/sr
        def tone(hz):
            return np.tile(np.sin(2*np.pi*hz*t), (2, 1)).astype('f')

        voice, guitar = .3*tone(375), .12*tone(637)
        remainder = .12*voice + .06*tone(1200)
        sources = dict(guitar=guitar + .08*voice, bass=.2*tone(64),
                       drums=.09*tone(8100), remainder=remainder)
        guide = voice.copy()
        guide[:, sr:] = 0
        changes = stem_corrections(sources, voice, guide, ['guitar'], sr)
        self.assertEqual(set(changes), {'guitar', 'remainder'})
        middle = slice(sr//4, 3*sr//4)
        for key, delta in changes.items():
            before = sources[key][:, middle]
            after = before + delta[:, middle]
            vocal = voice[0, middle]
            self.assertLess(np.linalg.norm(after@vocal), np.linalg.norm(before@vocal)*.15)
            np.testing.assert_allclose(delta[:, sr+4096:], 0, atol=1.e-7)
        for key, hz in [('guitar', 637), ('remainder', 1200)]:
            original = tone(hz)[0, middle]
            loss = changes[key][:, middle] @ original / len(original)
            np.testing.assert_allclose(loss, 0, atol=.0001)

    def test_only_unambiguous_tails_are_returned_to_their_source(self):
        x = np.tile(np.sin(np.arange(44100)*.07), (2, 1)).astype('f')
        voice = np.zeros_like(x)
        sources = dict(guitar=.2*x, remainder=.04*x)
        changes = stem_corrections(sources, voice, None, ['guitar'])
        np.testing.assert_allclose(changes['guitar'] + changes['remainder'], 0, atol=1.e-7)
        self.assertLess(np.linalg.norm(sources['remainder'] + changes['remainder']),
                        .1*np.linalg.norm(sources['remainder']))
        # 两件乐器都能解释同一段时，不给混合音强加一个乐器名。
        sources['piano'] = sources['guitar'].copy()
        changes = stem_corrections(sources, voice, None, ['guitar', 'piano'])
        np.testing.assert_array_equal(changes['remainder'], 0)
        with self.assertRaises(ValueError):
            stem_corrections(sources, voice, voice[:, :-1], ['guitar'])

    def test_silent_or_absent_voice_preserves_sum(self):
        rng = np.random.default_rng(876)
        parts = empty_tracks(10771)
        for track in parts.values():
            track[:] = rng.normal(0, .02, track.shape)
        original = sum(parts.values())
        np.testing.assert_array_equal(clean_accompaniment(parts), original)
        parts['vocals'] = np.zeros_like(original)
        parts['lead-vocal'] = parts['piano'].copy()
        np.testing.assert_array_equal(clean_accompaniment(parts), original)
        # 只有很弱的乐器串入人声轨，不能把它从伴奏里减掉。
        parts['vocals'] = .001*parts['piano']
        np.testing.assert_array_equal(clean_accompaniment(parts), original)

    def test_suppresses_voice_but_keeps_bass_and_stereo_notes(self):
        for sr in (44100, 48000):
            with self.subTest(sr=sr):
                t = np.arange(2*sr)/sr

                def tone(hz):
                    return np.sin(2*np.pi*hz*t).astype('f')

                parts = empty_tracks(t.size)
                parts['vocals'] = np.tile(.3*tone(243), (2, 1))
                parts['other'][:] = .15*parts['vocals']
                parts['bass'][:] = .13*tone(65)
                parts['piano'][0] = .07*tone(543)
                parts['piano'][1] = .1*tone(644)
                for with_guides in (False, True):
                    if with_guides:
                        parts['lead-vocal'] = 1.4*parts['vocals']
                        parts['back-vocal'] = parts['vocals'].copy()
                    original = {k: x.copy() for k, x in parts.items()}
                    cleaned = clean_accompaniment(parts, sr)
                    self.assertEqual(cleaned.dtype, np.float32)
                    self.assertEqual(cleaned.shape, (2, t.size))
                    for key in original:
                        np.testing.assert_array_equal(parts[key], original[key])
                    # 用已知参考频率逐声道检查相位、电平和人声残余幅度。
                    for hz, expected in [(65, [.13, .13]), (543, [.07, 0]), (644, [0, .1])]:
                        projection = cleaned @ tone(hz) / sr
                        np.testing.assert_allclose(projection, expected, atol=.0005)
                    self.assertLess(np.max(np.abs(cleaned @ tone(243) / sr)), .004)

    def test_short_mono_and_block_edges(self):
        rng = np.random.default_rng(107)
        for n in (0, 19, 128*512 - 1, 128*512 + 7, 2*128*512 + 31):
            with self.subTest(n=n):
                parts = empty_tracks(n)
                wave = rng.uniform(-.08, .08, n).astype('f')
                parts['vocals'] = wave
                parts['other'] = wave[None]*.1
                actual = clean_accompaniment(parts)
                self.assertEqual(actual.shape, (2, n))
                np.testing.assert_array_equal(actual[0], actual[1])
                self.assertTrue(np.isfinite(actual).all())
                if n > 65536:
                    # 对照从不同块边界开始的重叠区间，结果不应随分批位置变化。
                    shifted = clean_accompaniment({k: x[..., 512:] for k, x in parts.items()})
                    np.testing.assert_allclose(shifted[:, 4096:], actual[:, 4608:], atol=1e-7)

    def test_transient_and_non_singing_passage(self):
        sr = 44100
        parts = empty_tracks(2*sr)
        t = np.arange(2*sr)/sr
        parts['vocals'] = np.tile(.4*np.sin(2*np.pi*345*t), (2, 1)).astype('f')
        parts['vocals'][:, sr:] = 0
        parts['other'][:] = parts['vocals']*.15
        parts['guitar'][:] = .07*np.sin(2*np.pi*440*t)
        before = clean_accompaniment(parts)
        pulse = np.random.default_rng(2026).normal(0, .22, 4410)*np.exp(-26*t[:4410])
        parts['drums'][:, 11025:11025+len(pulse)] = pulse
        after = clean_accompaniment(parts)
        drum = parts['drums']
        self.assertLess(np.linalg.norm(after-before-drum), .11*np.linalg.norm(drum))
        np.testing.assert_array_equal(after[:, sr+4096:], parts['guitar'][:, sr+4096:])

    def test_rejects_invalid_or_misaligned_tracks(self):
        parts = empty_tracks(1024)
        for bad in [np.zeros((2, 1019)), np.zeros((3, 1024)), np.full((2, 1024), np.nan)]:
            with self.assertRaises(ValueError):
                clean_accompaniment({**parts, 'lead-vocal': bad})
        with self.assertRaises(ValueError):
            clean_accompaniment(parts, sr=0)
