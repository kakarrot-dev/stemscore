"""用确定性的合成信号验证自动估计，不读取模型或用户音频。"""

import json
import unittest

import numpy as np

from analysis_audio import analyze, enrich_structure


SR = 8000
NAMES = ('drums', 'piano', 'guitar', 'bass', 'other', 'vocals')


def silent(length):
    return {name: np.zeros((2, length), dtype='f') for name in NAMES}


def tone(pitch, frames):
    hz = 440 * 2 ** ((pitch - 69)/12)
    return .1 * np.sin(2 * np.pi * hz * np.arange(frames)/SR)


def progression(chords):
    return np.concatenate([sum(tone(p, 2*SR) for p in chord) for chord in chords])


class AnalysisTests(unittest.TestCase):
    def test_click_tempos_and_no_harmony(self):
        for bpm in (72, 87, 120, 145, 180):
            with self.subTest(bpm=bpm):
                parts = silent(12 * SR)
                for start in np.arange(.13, 12, 60 / bpm):
                    i = round(start*SR)
                    parts['drums'][:, i:i+30] = .5
                result = analyze(parts, SR)
                self.assertAlmostEqual(result['bpm'], bpm, delta=.6)
                self.assertGreater(result['tempoConfidence'], .5)
                self.assertLessEqual(result['tempoConfidence'], 1)
                self.assertIsNone(result['key'])
                self.assertEqual(result['chords'], [])

    def test_sparse_part_and_rhythm_without_clear_drums(self):
        parts = silent(12 * SR)
        parts['drums'][:] = np.random.default_rng(8).normal(0, .02, 12 * SR)
        parts['piano'][:, SR:SR + 800] = tone(60, 800)
        for i in range(0, 12 * SR, SR//2):
            parts['bass'][:, i:i+800] = tone(40, 800)
        result = analyze(parts, SR)
        self.assertTrue(result['signals']['piano']['active'])
        self.assertAlmostEqual(result['bpm'], 120, delta=.6)
        self.assertIsNone(result['key'])

    def test_major_key_chord_names_and_times(self):
        c, f, g, am = (60, 64, 67), (53, 57, 60), (55, 59, 62), (57, 60, 64)
        pitches = progression([c, g, am, f, c, f, g, c])
        parts = silent(len(pitches))
        parts['piano'][:] = pitches
        before = parts['piano'].copy()
        result = analyze(parts, SR)
        np.testing.assert_array_equal(parts['piano'], before)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['key'], 'C 大调')
        self.assertTrue(0 < result['keyConfidence'] <= 1)
        self.assertEqual([c['name'] for c in result['chords']], 'C G Am F C F G C'.split())
        previous = 0
        for index, chord in enumerate(result['chords']):
            self.assertLessEqual(previous, chord['start'])
            self.assertAlmostEqual(chord['start'], 2*index, delta=.25)
            self.assertAlmostEqual(chord['end'], 2*index + 2, delta=.25)
            self.assertTrue(0 < chord['confidence'] <= 1)
            previous = chord['end']

    def test_minor_key_antiphase_and_low_level_bleed(self):
        am, f, c, g = (57, 60, 64), (53, 57, 60), (60, 64, 67), (55, 59, 62)
        dm, e = (50, 53, 57), (52, 56, 59)
        pitches = progression([am, f, c, g, am, dm, e, am])
        parts = silent(len(pitches))
        parts['guitar'][:] = [pitches, -pitches]
        parts['vocals'][:] = pitches * .001
        parts['kick'] = parts['guitar']
        result = analyze(parts, SR)
        self.assertEqual(result['key'], 'A 小调')
        self.assertEqual([c['name'] for c in result['chords']], 'Am F C G Am Dm E Am'.split())
        self.assertEqual(set(result['signals']), set(NAMES))
        self.assertTrue(result['signals']['guitar']['active'])
        self.assertFalse(result['signals']['vocals']['active'])

    def test_silence_noise_and_single_note(self):
        n = 8 * SR
        sustained = sum(tone(32 + 12*np.log2(i), n) / i**.8 for i in range(1, 10))
        for sound in (np.zeros(0), np.zeros(1), np.zeros(n), np.full(n, .2),
                      tone(57, n), sustained, tone(60, n) + tone(64, n),
                      np.random.default_rng(22).normal(0, .02, n)):
            with self.subTest(frames=len(sound), peak=max(sound, default=0)):
                parts = silent(len(sound))
                parts['other'][:] = sound
                result = analyze(parts, SR)
                json.dumps(result, allow_nan=False)
                self.assertIsNone(result['bpm'])
                self.assertEqual(result['tempoConfidence'], 0.)
                self.assertIsNone(result['key'])
                self.assertEqual(result['keyConfidence'], 0.)
                self.assertEqual(result['chords'], [])
                self.assertEqual(result['signals']['piano'], dict(active=False, rmsDb=-120.))

    def test_one_chord_is_insufficient_for_key(self):
        parts = silent(SR*9)
        parts['piano'][:, SR:3*SR] = progression([(60, 64, 67)])
        parts['piano'][:, 6*SR:8*SR] = progression([(60, 64, 67)])
        result = analyze(parts, SR)
        self.assertIsNone(result['key'])
        self.assertEqual([c['name'] for c in result['chords']], ['C', 'C'])
        self.assertLess(result['chords'][0]['end'], 3.3)
        self.assertGreater(result['chords'][1]['start'], 5.7)

    def test_sevenths_suspensions_and_added_ninth(self):
        chord_tones = [(60, 64, 67, 71), (57, 60, 64, 67), (55, 59, 62, 65),
                       (60, 62, 67), (60, 65, 67), (60, 64, 67, 74)]
        pitches = progression(chord_tones)
        parts = silent(len(pitches))
        parts['piano'][:] = pitches
        parts['bass'][:] = progression([(36,), (33,), (31,), (36,), (36,), (36,)])
        timeline = analyze(parts, SR)['chords']
        self.assertEqual([c['name'] for c in timeline], 'Cmaj7 Am7 G7 Csus2 Csus4 Cadd9'.split())
        for i, chord in enumerate(timeline):
            self.assertAlmostEqual(chord['start'], 2*i, delta=.25)
            self.assertTrue(0 < chord['confidence'] <= 1)

    def test_inversions_require_sustained_bass_and_ignore_passing_notes(self):
        parts = silent(6*SR)
        parts['piano'][:] = progression([(60, 64, 67)] * 3)
        parts['bass'][:] = progression([(36,), (40,), (43,)])
        parts['bass'][:, SR:SR + SR//4] = tone(40, SR//4)
        parts['guitar'][:, SR:SR + SR//4] = tone(71, SR//4)
        timeline = analyze(parts, SR)['chords']
        self.assertEqual([c['name'] for c in timeline], ['C', 'C/E', 'C/G'])
        self.assertAlmostEqual(timeline[1]['start'], 2., delta=.15)
        self.assertAlmostEqual(timeline[2]['start'], 4., delta=.15)

    def test_measured_meter_and_repeated_phrases_preserve_pickup(self):
        a = [(60, 64, 67), (55, 59, 62), (57, 60, 64), (53, 57, 60)]
        b = [(50, 53, 57), (52, 56, 59)] * 2
        y = progression(a + b + a)
        parts = silent(len(y) + SR//4)
        parts['guitar'][:, SR//4:] = [y, -y]
        beats = np.arange(.25, 24., .5).tolist()
        analysis = dict(beats=beats.copy(), downbeats=beats[::4])
        self.assertIsNone(enrich_structure(analysis, parts, SR))
        self.assertEqual(analysis['beats'], beats)
        self.assertEqual(analysis['downbeats'], beats[::4])
        self.assertEqual(analysis['meter'], [4, 4])
        self.assertEqual(analysis['firstDownbeat'], .25)
        self.assertEqual(analysis['cues'], [[.25, 'A 段'], [8.25, 'B 段'], [16.25, 'A 段（重复）']])
        json.dumps(analysis, allow_nan=False)
        parts['guitar'][:] = tone(60, len(y) + SR//4)
        enrich_structure(analysis, parts, SR)
        self.assertEqual(analysis['cues'], [])

    def test_ignore_unreliable_meter_and_skip_spurious_first_downbeat(self):
        parts = silent(16*SR)
        beats = np.arange(.25, 16., .5).tolist()
        for indices in ([], [0, 4, 8], [0, 3, 7, 10, 14], [0, 5, 10, 15], [0, 4, 4, 8, 12],
                        [0, 4, 8, 12, 16, 20, 24, 27, 30]):
            result = dict(beats=beats, downbeats=[beats[i] for i in indices])
            enrich_structure(result, parts, SR)
            self.assertIsNone(result['meter'])
            self.assertIsNone(result['firstDownbeat'])
            self.assertEqual(result['cues'], [])
        result = dict(beats=beats, downbeats=[beats[0]] + beats[2::3])
        enrich_structure(result, parts, SR)
        self.assertEqual(result['meter'], [3, 4])
        self.assertEqual(result['firstDownbeat'], beats[2])
        self.assertEqual(result['cues'], [])

    def test_invalid_audio(self):
        parts = silent(5000)
        with self.assertRaises(ValueError):
            analyze(parts, 0)
        parts['piano'][0, 122] = np.nan
        with self.assertRaises(ValueError):
            analyze(parts, SR)
        parts['piano'] = np.empty((1, 5000))
        with self.assertRaises(ValueError):
            analyze(parts, SR)


if __name__ == '__main__':
    unittest.main()
