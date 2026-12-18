"""手工注入串音，验证首级人声基准的投影和波形误差。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from benchmark_vocals import benchmark, measure, references


class VocalBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.voice = np.array([[.5, .25, -.5], [-.5, .25, .5]])
        self.music = np.array([[.25, .5, 0], [-.25, .5, 0]])
        self.refs = {'人声': self.voice, '伴奏': self.music}

    def test_projection_distinguishes_bleed_even_when_remix_is_exact(self):
        vocals = .75*self.voice + .125*self.music
        backing = .25*self.voice + .875*self.music
        result = measure(self.refs, vocals, backing)
        np.testing.assert_allclose(result['gains']['人声'], [.75, .25])
        np.testing.assert_allclose(result['gains']['伴奏'], [.125, .875])
        self.assertEqual(result['peak'], 0.)
        self.assertEqual(result['rms'], 0.)
        self.assertTrue(np.isfinite(result['vocal_snr']))
        dropped = measure(self.refs, np.zeros_like(vocals), self.music)
        self.assertEqual(dropped['vocal_snr'], 0.)
        self.assertEqual(dropped['backing_snr'], np.inf)
        self.assertEqual(dropped['peak'], .5)

    def test_unusable_references_or_predictions(self):
        for bad in (self.voice * .5, self.music * 0, self.music[:, :-1], self.music * np.nan):
            with self.assertRaises(ValueError):
                measure({'人声': self.voice, '伴奏': bad}, self.voice, self.music)
        with self.assertRaises(ValueError):
            measure(self.refs, self.voice * np.nan, self.music)
        with self.assertRaises(ValueError):
            measure({'人声': self.voice * np.nan, '伴奏': self.music}, self.voice, self.music)

    def test_missing_mega_head_counts_as_missed_vocals(self):
        with patch('benchmark_vocals.references', return_value=self.refs), \
                patch('benchmark_vocals.torch.set_num_threads'), \
                patch('benchmark_vocals.split.extract_candidates', return_value={}) as extract, \
                patch('benchmark_vocals.sys.stderr'):
            result, _, _, _ = benchmark('Mega 53', None, None)
        self.assertTrue(extract.call_args.kwargs['reference'])
        np.testing.assert_array_equal(extract.call_args.args[0].numpy(), self.voice + self.music)
        self.assertEqual(result['vocal_snr'], 0.)
        np.testing.assert_allclose(result['gains']['人声'], [0., 1.])

    def test_local_references_keep_levels_and_reject_different_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            voice, music = root/'voice.wav', root/'music.wav'
            sf.write(voice, np.tile(self.voice, 4000).T, 44100)
            sf.write(music, np.tile(self.music, 4000).T, 44100)
            tracks = references(voice, music, root)
            for name, data in self.refs.items():
                np.testing.assert_array_equal(tracks[name], np.tile(data, 4000))
            sf.write(music, np.tile(self.music, 4001).T, 44100)
            with self.assertRaisesRegex(ValueError, '采样数'):
                references(voice, music, root)
