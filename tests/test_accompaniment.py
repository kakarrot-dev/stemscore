"""伴奏试听只使用录音，清理后不改变原六轨。"""
import unittest

import numpy as np

from accompaniment import clean_accompaniment, partition_stem, split_vocals, stem_corrections


STEMS = ('guitar', 'piano', 'bass', 'drums', 'other')


def empty_tracks(n):
    return {key: np.zeros((2, n), dtype='f') for key in STEMS}


class VocalPartsTests(unittest.TestCase):
    sr = 44100

    def setUp(self):
        t = np.arange(2*self.sr)/self.sr
        self.lead = np.array([[.18], [.1]], 'f')*np.sin(2*np.pi*220*t+.5).astype('f')
        self.harmony = np.array([[.06], [-.09]], 'f')*np.sin(2*np.pi*370*t+1).astype('f')

    def test_aligned_singers_preserve_stereo_and_endpoints(self):
        vocals = self.lead + self.harmony
        candidates = {'lead-vocal': self.lead.copy(), 'back-vocal': self.harmony.copy()}
        parts = split_vocals(vocals, candidates, self.sr)
        self.assertEqual(parts.keys(), candidates.keys())
        for name, expected in [('lead-vocal', self.lead), ('back-vocal', self.harmony)]:
            self.assertEqual(parts[name].dtype, np.float32)
            np.testing.assert_array_equal(candidates[name], expected)
            np.testing.assert_allclose(parts[name], expected, atol=1e-7)
        np.testing.assert_array_equal(vocals, self.lead+self.harmony)
        np.testing.assert_allclose(sum(parts.values()), vocals, atol=1e-7)

    def test_short_harmony_across_blocks_and_unassigned_sound(self):
        # 和声只在长独唱中的半秒出现。两个候选的增益均偏高，不能直接叠加。
        lead = np.tile(self.lead, 5)
        start = 5*128*512 - self.sr//4
        stop = start+self.sr//2
        harmony = np.zeros_like(lead)
        harmony[:, start:stop] = self.harmony[:, :stop-start]
        unknown = .025*np.sin(np.arange(lead.shape[1])*2*np.pi*810/self.sr).astype('f')
        vocals = lead+harmony+unknown
        # 和声候选在其他时段含主唱副本，不能凭全曲相关性否决这句和声。
        guide = .4*lead
        guide[:, start:stop] = 1.3*harmony[:, start:stop]
        guides = {'lead-vocal': 1.4*lead, 'back-vocal': guide}
        parts = split_vocals(vocals, guides, self.sr)
        self.assertEqual(set(parts), {'lead-vocal', 'back-vocal', 'vocal-remainder'})
        np.testing.assert_allclose(sum(parts.values()), vocals, atol=1e-7)
        central = slice(start+self.sr//10, stop-self.sr//10)
        for key, ref in [('lead-vocal', lead), ('back-vocal', harmony), ('vocal-remainder', unknown)]:
            np.testing.assert_allclose(parts[key][:, central]-ref[..., central], 0, atol=.001)
        self.assertLess(np.max(np.abs(parts['back-vocal'][:, :start-self.sr//10])), 1e-6)

    def test_single_voice_bleed_echo_and_brief_overlap_do_not_split(self):
        a, b = self.lead, self.harmony
        # 变音旋律的长延迟回声，不同音高同时出现仍是同一份录音。
        delay = 3*self.sr//10
        song = np.concatenate([y[:, :delay] for y in [a, b]*8], axis=1)
        echo = np.pad(.3*song[:, :-delay], ((0, 0), (delay, 0)))
        copy = np.roll(a, 42, axis=1)
        indices = np.arange(a.shape[1])
        alternate = indices < self.sr
        for name, lead, back in [('weak', a, .01*b), ('same', a, .5*a),
                                 ('reverb', a, .25*copy+.1*np.roll(a, 1200, axis=1)),
                                 ('anti', a, -.3*copy), ('echo', song, echo), ('early', echo, song),
                                 ('alternate', a*alternate, b*~alternate), ('spike', a, b*(indices < 500))]:
            with self.subTest(name=name):
                guides = {'lead-vocal': lead, 'back-vocal': back}
                self.assertEqual(split_vocals(lead+back, guides, self.sr), {})
        self.assertEqual(split_vocals(a, {'lead-vocal': a, 'back-vocal': b}, self.sr), {})

    def test_instrument_bleed_is_not_harmony_and_quiet_vocal_copy_is_safe(self):
        guide = {'lead-vocal': self.lead, 'back-vocal': self.harmony}
        vocals = self.lead + self.harmony
        self.assertFalse(split_vocals(vocals, guide, instruments={'piano': 2*self.harmony}))
        for gain in (.01, -.01):
            tracks = split_vocals(vocals, guide, instruments={'piano': gain*self.harmony})
            np.testing.assert_allclose(tracks['back-vocal'], self.harmony, atol=1e-7)
        piano = 2*self.harmony
        piano[:, self.sr:] = 0
        tracks = split_vocals(vocals, guide, instruments={'piano': piano})
        np.testing.assert_allclose(tracks['back-vocal'][:, :self.sr//2], 0, atol=1e-7)
        np.testing.assert_allclose(tracks['back-vocal'][:, -self.sr//2:], self.harmony[:, -self.sr//2:], atol=.001)
        np.testing.assert_allclose(sum(tracks.values()), vocals, atol=1e-7)

    def test_echo_of_one_short_phrase_in_a_long_solo(self):
        t = np.arange(10*self.sr)/self.sr
        # 非重复滑音在相隔 300 ms 的帧中音高不同，单靠局部频谱会误认成和声。
        hz = 350 + 130*np.tanh(t-3.8)
        lead = np.array([[.15], [.12]], 'f')*np.sin(2*np.pi*np.cumsum(hz)/self.sr).astype('f')
        delay = 3*self.sr//10
        start = 7*self.sr//2
        end = start+self.sr
        echo = np.zeros_like(lead)
        echo[:, start:end] = .4*lead[:, start-delay:end-delay]
        for right in (1, 0, -1):
            shifted = echo.copy()
            shifted[1] *= right
            for a, b in [(lead, shifted), (shifted, lead)]:
                with self.subTest(right=right, echo_first=a is shifted):
                    guides = {'lead-vocal': a, 'back-vocal': b}
                    self.assertEqual(split_vocals(a+b, guides, self.sr), {})

    def test_opposite_pan_preserves_independent_harmony_but_rejects_echo(self):
        lead, harmony = self.lead.copy(), self.harmony.copy()
        lead[1] = harmony[0] = 0
        guides = {'lead-vocal': lead, 'back-vocal': harmony}
        parts = split_vocals(lead+harmony, guides, self.sr)
        np.testing.assert_allclose(parts['back-vocal'], harmony, atol=1e-7)
        # 滑音使原声与延迟副本在同一时刻具有不同的频率。
        t = np.arange(lead.shape[1])/self.sr
        lead[0] = .15*np.sin(2*np.pi*(220*t + 100*t*t))
        delay = self.sr//4
        echo = np.zeros_like(lead)
        echo[1, delay:] = .5*lead[0, :-delay]
        guides['back-vocal'] = echo
        self.assertEqual(split_vocals(lead+echo, guides, self.sr), {})

    def test_missing_and_invalid_singer_guides(self):
        a = self.lead
        for guides in ({}, {'lead-vocal': a}, {'back-vocal': a}):
            self.assertEqual(split_vocals(a, guides, self.sr), {})
        self.assertEqual(split_vocals(a[:, :0], {'lead-vocal': a[:, :0], 'back-vocal': a[:, :0]}, self.sr), {})
        for bad in (a[0], a[:1], a[:, 1:], np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                split_vocals(a, {'lead-vocal': a, 'back-vocal': bad}, self.sr)
        with self.assertRaises(ValueError):
            split_vocals(a, {}, 0)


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
