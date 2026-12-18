"""用可核对的独立声部检查候选筛选、音符去重和 FLAC / MIDI 配对。"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf
import torch

import instruments
import split
import score_project
from transcribe import _candidates


class InstrumentTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(2 * split.SR) / split.SR
        def tone(hz, start):
            phase = 2 * np.pi * hz * t
            y = (.3 * np.sin(phase) + .12 * np.sin(2 * phase) + .05 * np.sin(3 * phase))
            y *= (t >= start) & (t < start + .85)
            return np.stack([y, y]).astype('f')

        self.low = tone(220, .2)
        self.high = tone(329.63, .65)
        self.base = {k: np.zeros_like(self.low) for k in list(split.labels)[:6]}
        self.base['guitar'] = self.low + self.high
        self.extra = {'acoustic-guitar': self.low, 'electric-guitar': self.high}

    def test_single_vocal_output_preserves_channel_order_and_length(self):
        class SingleHead:
            stft_kwargs = {'hop_length': 64}

            def __call__(self, batch):
                return batch.clone()

        audio = np.stack([self.low[0], self.high[1]])
        with tempfile.TemporaryDirectory() as folder, \
                patch('instruments._load', return_value=(SingleHead(), ['vocal'])) as loader:
            stems = instruments.extract_candidates(torch.from_numpy(audio), folder, folder,
                                                    lambda *_: None, reference=True)
            self.assertTrue(loader.call_args.kwargs['reference'])
            self.assertEqual(set(stems), {'vocal'})
            np.testing.assert_allclose(stems['vocal'], audio, atol=1.e-7)

    def test_select_covers_parent_and_rejects_leakage(self):
        candidates = dict(self.extra, synth=self.low, accordion=self.low * .01)
        chosen = instruments.select(candidates, self.base)
        self.assertEqual(set(chosen), set(self.extra))
        self.assertFalse(instruments.select({'acoustic-guitar': self.low}, self.base))
        self.base['other'] = self.high
        # 增益不同的同源候选也不能重复导出。
        chosen = instruments.select({'flute': self.high, 'oboe': self.high * .5}, self.base)
        self.assertEqual(list(chosen), ['flute'])

    def test_instrument_or_section_not_both(self):
        self.base['other'] = self.base['guitar']
        self.base['guitar'] = np.zeros_like(self.low)
        section = {'strings': self.base['other']}
        solo = dict(section, violin=self.high, cello=self.low)
        self.assertEqual(set(instruments.select(solo, self.base)), {'violin', 'cello'})
        partial = dict(section, violin=.3 * self.high)
        self.assertEqual(set(instruments.select(partial, self.base)), {'strings'})

    def test_section_and_member_can_alternate_but_never_stack(self):
        t = np.arange(2 * split.SR) / split.SR
        group = np.tile(.1*np.sin(2*np.pi*330*t), (2, 1)).astype('f')
        for section, key in [('strings', 'violin'), ('brass', 'trumpet'), ('woodwind', 'flute')]:
            for inplace in (False, True):
                with self.subTest(section=section, inplace=inplace):
                    member = group.copy()
                    member[:, split.SR:] *= .3
                    raw = {section: group.copy(), key: member}
                    chosen = instruments.select(raw, {'other': group}, inplace=inplace)
                    self.assertEqual(set(chosen), set(raw))
                    self.assertFalse(np.any(chosen[section] * chosen[key]))
                    left, right = slice(0, split.SR-300), slice(split.SR+300, None)
                    np.testing.assert_array_equal(chosen[key][:, left], group[:, left])
                    np.testing.assert_array_equal(chosen[section][:, right], group[:, right])
                    if not inplace:
                        np.testing.assert_array_equal(raw[section], group)
                        np.testing.assert_array_equal(raw[key][:, right], group[:, right] * .3)

    def test_harmonics_confirm_unison_even_with_a_quiet_keyboard(self):
        # 同音齐奏基频同相，只有二次谐波和音量不同。应先通过初筛才有机会定轨。
        phase = 2*np.pi*220*np.arange(2 * split.SR)/split.SR
        def keys(harmonic):
            return np.tile(.1*(np.sin(phase)+harmonic*np.sin(2*phase)), (2, 1)).astype('f')

        piano = keys(.12)
        for gain in (1., .08):
            with self.subTest(gain=gain):
                other = gain * keys(.85)
                raw = {'acoustic-piano': piano, 'digital-piano': other}
                chosen = instruments.select(raw, {'piano': piano + other})
                self.assertEqual(set(chosen), set(raw))
                for key, audio in raw.items():
                    np.testing.assert_array_equal(chosen[key], audio)
        for gain in (.3, -.3):
            raw = {'acoustic-piano': piano, 'digital-piano': gain*piano}
            self.assertEqual(list(instruments.select(raw, {'piano': piano})), ['acoustic-piano'])

    def test_short_delayed_copies_do_not_hide_later_quiet_solo(self):
        t = np.arange(2 * split.SR) / split.SR
        organ = np.tile(.1*np.sin(2*np.pi*220*t), (2, 1)).astype('f')
        solo = np.tile(.004*np.sin(2*np.pi*330*t), (2, 1)).astype('f')
        solo[:, :split.SR] = 0
        for gain, lag in [(.3, 44), (.3, -44), (-.3, 60)]:
            with self.subTest(gain=gain, lag=lag):
                copy = gain*np.roll(organ, lag, axis=1)
                copy[:, split.SR:] = solo[:, split.SR:]
                raw = {'synth': copy, 'organ': organ}
                chosen = instruments.select(raw, {'other': organ + solo})
                self.assertEqual(set(chosen), set(raw))
                self.assertFalse(chosen['synth'][:, :split.SR].any())
                np.testing.assert_array_equal(chosen['synth'][:, split.SR+300:], solo[:, split.SR+300:])

    def test_refinement_does_not_create_opposite_polarity_residue(self):
        t = np.arange(2 * split.SR) / split.SR
        piano = np.tile(.1*np.sin(2*np.pi*220*t), (2, 1)).astype('f')
        parts = {'piano': .75*piano, 'other': .25*piano, 'guitar': np.zeros_like(piano)}
        # 把 0.75 改成 1.1 会让剩余录音从 0.25 变成 -0.1，余量虽小却制造串音。
        self.assertFalse(instruments.refine_groups({'acoustic-piano': 1.1*piano}, parts))
        np.testing.assert_array_equal(parts['other'], .25*piano)
        estimate = piano.copy()
        estimate[:, split.SR:] *= 1.1
        self.assertTrue(instruments.refine_groups({'acoustic-piano': estimate}, parts))
        np.testing.assert_allclose(parts['piano'][:, :split.SR-300], piano[:, :split.SR-300], atol=1e-8)
        np.testing.assert_array_equal(parts['piano'][:, split.SR:], .75*piano[:, split.SR:])
        np.testing.assert_allclose(sum(parts.values()), piano, atol=1e-8)

    def test_quiet_solo_can_clear_local_thresholds(self):
        lead = np.tile(self.low, 3)
        quiet = np.concatenate([np.zeros_like(lead), self.high * .035], axis=1)
        parent = np.concatenate([lead, self.high * .035], axis=1)
        selected = instruments.select({'electric-guitar': quiet}, {'guitar': parent})
        self.assertEqual(list(selected), ['electric-guitar'])
        self.assertFalse(instruments.select({'electric-guitar': .01 * parent}, {'guitar': parent}))

    def test_rejected_windows_are_not_sent_to_transcription(self):
        # 前四秒实际是贝斯，最后不足两秒的吉他独奏必须保留。
        false = np.tile(self.low, 2)
        ending = self.high[:, :round(1.5 * split.SR)]
        candidate = np.concatenate([false, ending], axis=1)
        parents = {'bass': np.concatenate([false, np.zeros_like(ending)], axis=1),
                   'guitar': np.concatenate([np.zeros_like(false), ending], axis=1)}
        selected = instruments.select({'electric-guitar': candidate}, parents)['electric-guitar']
        self.assertFalse(selected[:, :false.shape[-1]].any())
        np.testing.assert_array_equal(selected[:, false.shape[-1]:], ending)
        np.testing.assert_array_equal(candidate[:, :false.shape[-1]], false)

    def test_short_piano_gaps_need_two_anchors_and_no_bleed(self):
        sr = 8000
        t = np.arange(4 * sr) / sr
        piano = np.tile(.2 * np.sin(2*np.pi*220*t), (2, 1))
        electric = np.tile(.1 * np.sin(2*np.pi*330*t), (2, 1))
        for start, length, support, gain, bleed, keep in [
                (6, 1, .38, 1., False, True), (6, 2, .38, 1., False, True),
                (6, 3, .38, 1., False, False), (0, 1, .38, 1., False, False),
                (6, 1, .14, 1., False, False), (6, 1, .38, .4, False, False),
                (6, 1, .38, 1., True, False)]:
            with self.subTest(start=start, length=length, support=support, gain=gain, bleed=bleed):
                gap = slice(start * sr // 5, (start + length) * sr // 5)
                candidate = piano.copy()
                candidate[:, gap] *= gain
                parent = candidate.copy()
                parent[:, gap] *= support
                vocals = np.zeros_like(candidate)
                if bleed:
                    vocals[:, gap] = candidate[:, gap]
                selected = instruments.select(
                    {'acoustic-piano': candidate, 'digital-piano': electric},
                    {'piano': parent + electric, 'vocals': vocals}, sr)
                actual = selected['acoustic-piano'][:, gap]
                np.testing.assert_array_equal(actual, candidate[:, gap] if keep else 0.)

    def test_new_drum_heads_and_first_audible_block(self):
        class Model:
            stft_kwargs = {'hop_length': 16}
            calls = 0

            def __call__(self, x):
                self.calls += 1
                return x[:, None].repeat(1, len(names), 1, 1) * (.01 if self.calls == 1 else .1)

        names = ['kick', 'snare', 'hh', 'toms', 'tambourine', 'congas', 'percussion']
        step = Model.stft_kwargs['hop_length'] * 384
        x = torch.ones((2, 3 * step))
        with tempfile.TemporaryDirectory() as tmp, patch('instruments._load', return_value=(Model(), names)):
            _, drums = instruments.separate_instruments(x, {}, tmp, tmp, lambda *_: None)
            self.assertEqual(set(drums), {'kick', 'snare', 'hats', 'toms', 'tambourine', 'congas', 'percussion'})
            np.testing.assert_allclose(drums['toms'][:, step + 500:], .1)
            self.assertFalse(drums['toms'][:, :step].any())

    def test_drum_guides_keep_short_fills_and_tail_aligned_windows(self):
        sr = split.SR
        t = np.arange(round(2.05*sr))/sr
        hit = (.01*np.sin(2*np.pi*200*t) * ((t >= .06) & (t < .08))).astype('f')
        hit = torch.from_numpy(np.stack([hit, hit]))

        class Model:
            stft_kwargs = {'hop_length': 512}

            def __call__(self, x):
                return torch.nn.functional.pad(hit, (0, x.shape[-1]-hit.shape[-1]))[None]

        # 后面有强伴奏时仅短窗能检出，前面有强击时仅对齐曲尾的长窗能检出。
        for loud in (t > .15, t < .04):
            mix = hit + torch.from_numpy((.5*np.sin(2*np.pi*70*t)*loud).astype('f'))
            with tempfile.TemporaryDirectory() as tmp, patch('instruments._load', return_value=(Model(), ['toms'])):
                raw = instruments.extract_candidates(mix, tmp, tmp, lambda *_: None)
                np.testing.assert_array_equal(raw['toms'], hit.numpy())

    def score(self, extra, notes, info=None):
        with tempfile.TemporaryDirectory() as tmp, patch(
                'score_project.transcribe_with_bends', return_value=(notes, {})):
            if info is None:
                info = {}
            info.update(signals={k: {'active': k != 'drums'} for k in self.base},
                        models=[], warnings=[])
            return score_project.score(self.base, extra, info, Path(tmp))[0]

    def test_partial_transcription_keeps_credible_recording(self):
        low = [[.2, .85, 57, 90]]
        both = low + [[.65, .85, 64, 85]]
        for parent, expected in [(both, {'guitar': both}), ([], {'acoustic-guitar': low})]:
            source = {'guitar': parent, 'acoustic-guitar': low, 'electric-guitar': []}
            self.assertEqual(self.score(self.extra, source), expected)

    def test_ambiguous_timbres_only_keep_confirmed_aggregate(self):
        extra = {'violin': self.high, 'saxophone': self.low + .6 * self.high}
        high = [[.65, .8, 64, 85]]
        both = [[.2, .8, 57, 90], [.66, .8, 64, 88]]
        for other, expected in [(both, {'other': both}), ([[.3, .2, 70, 55]], {})]:
            source = {'other': other, 'saxophone': both, 'violin': high}
            self.assertEqual(self.score(extra, source), expected)

    def test_local_conflict_preserves_third_track_and_later_phrase(self):
        other = self.low + self.high
        self.base['other'] = other
        extra = {'violin': self.high, 'saxophone': self.low + .6 * self.high, 'flute': self.low}
        # 同一段的长笛及随后独奏的小提琴都不参与冲突。
        third = [[.2, .8, 57, 85]]
        high = [[.65, .7, 64, 85]]
        later = [[1.4, .1, 64, 77]]
        source = {'other': third + high + later, 'saxophone': high,
                  'violin': high + later, 'flute': third}
        info = {}
        self.assertEqual(self.score(extra, source, info), {'other': high, 'violin': later, 'flute': third})
        self.assertEqual(info['residual'], ['other'])
        self.assertEqual(info['attribution']['violin']['kept'], 1)
        self.assertTrue(info['attribution']['violin']['review'])

    def test_parent_only_adds_independent_notes(self):
        low = [[.2, .85, 57, 90]]
        high = [[.65, .85, 64, 85]]
        # 重复起音、残响和无对应基频的泛音都不能成为新声部。
        parent = [[.22, .83, 57, 90]] + high + [[.88, .2, 64, 65], [1.1, .2, 76, 45]]
        info = {}
        result = self.score({'acoustic-guitar': self.low}, {'guitar': parent, 'acoustic-guitar': low}, info)
        self.assertEqual(result, {'guitar': high, 'acoustic-guitar': low})
        self.assertEqual(info['residual'], ['guitar'])
        self.assertEqual(info['attribution']['guitar']['candidates'], 4)
        self.assertEqual(info['attribution']['guitar']['kept'], 1)

    def test_other_has_no_unconfirmed_residual(self):
        self.base['other'] = self.low + self.high
        extra = {'violin': self.low, 'flute': self.high}
        one = [[.2, .85, 57, 90]]
        two = [[.65, .85, 64, 85]]
        combined = one + two + [[1.2, .15, 76, 42]]
        source = {'other': combined, 'violin': one, 'flute': two}
        self.assertEqual(self.score(extra, source), {'violin': one, 'flute': two})

    def test_held_pitch_survives_another_attack_and_prering(self):
        strength = np.zeros((88, 32))
        attacks = np.zeros_like(strength)
        strength[39] = .8
        strength[43, 16:] = .9
        attacks[39, 16], attacks[43, 16] = .81, .94
        levels = np.ones(32)
        levels[:3] = .004
        actual = _candidates(strength, attacks, levels, np.zeros((32, 264)), False)
        self.assertEqual([note[:3] for note in actual], [[3, 32, 60], [16, 32, 64]])

    def test_synchronous_unison_and_leakage(self):
        source = [[.2, .85, 57, 100]]
        echo = [[.22, .3, 57, 80]]
        notes = {'guitar': source, 'piano': echo}
        for recording, expected in [(.12 * self.low, []), (.85 * self.low, echo),
                                    (.12 * np.roll(self.low, 50, axis=1), echo)]:
            pair = {'guitar': self.low, 'piano': recording}
            result = instruments.suppress_bleed(notes, pair, split.SR)
            self.assertEqual(result, {'guitar': source, 'piano': expected})

    def test_unison_with_independent_phase_keeps_both_instruments(self):
        shifted = np.roll(self.low, 30, axis=1)
        self.base['guitar'] = self.low + shifted
        extra = {'acoustic-guitar': self.low, 'electric-guitar': shifted}
        note = [[.2, .85, 57, 90]]
        source = {k: note for k in ['guitar', *extra]}
        self.assertEqual(self.score(extra, source), {k: note for k in extra})

    def test_fragmented_bleed_ends_at_independent_attack(self):
        source = [[.2, .85, 57, 100]]
        fragments = [[.2, .2, 57, 50], [.4, .25, 57, 41], [.65, .35, 57, 47]]
        echo = self.low * .12
        start = round(.65 * split.SR)
        echo[:, start:] = np.roll(echo, 50, axis=1)[:, start:]
        result = instruments.suppress_bleed({'guitar': source, 'piano': fragments},
                                            {'guitar': self.low, 'piano': echo}, split.SR)
        self.assertEqual(result, {'guitar': source, 'piano': fragments[2:]})

    def test_alternating_gains_can_hide_duplicate_recordings(self):
        voice = self.low.copy()
        harmony = self.low.copy()
        voice[:, :split.SR // 2] *= .06
        harmony[:, split.SR // 2:] *= .06
        audio = {'lead-vocal': voice, 'back-vocal': harmony}
        notes = {k: [[.2, .85, 57, 90]] for k in audio}
        self.assertTrue(instruments.overlapping(list(audio), audio, notes, split.SR))
        audio['back-vocal'] = np.roll(harmony, 50, axis=1)
        self.assertFalse(instruments.overlapping(list(audio), audio, notes, split.SR))

    def test_harmonics_in_a_second_copy_do_not_become_a_new_instrument(self):
        piano = [[.2 * n, .18, 57, 90] for n in range(1, 6)]
        guitar = piano + [[1.4, .1, 69, 40]]
        audio = {'piano': self.low, 'guitar': .3 * self.low + .1 * self.high}
        source = {'piano': piano, 'guitar': guitar}
        self.assertEqual(instruments.suppress_bleed(source, audio, split.SR), {'piano': piano})

    def test_independent_tail_survives_repeated_bleed(self):
        shared = [[.2 * n, .18, 57, 90] for n in range(1, 6)]
        tail = [[1.15, .35, 64, 81]]
        high = self.high.copy()
        high[:, :round(1.15 * split.SR)] = 0
        audio = {'piano': self.low, 'guitar': .2 * self.low + .2 * high}
        source = {'piano': shared, 'guitar': shared + tail}
        self.assertEqual(instruments.suppress_bleed(source, audio, split.SR), {'piano': shared, 'guitar': tail})

    def test_independent_flac_for_every_midi_track(self):
        # 注入已知分离录音。实际执行 Basic Pitch 转谱、文件写出与 MIDI 读回。
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch('score_project.separate_instruments', return_value=(self.extra, {})), \
                patch('score_project.beat_grid', return_value={}), \
                patch('score_project.ROOT', Path(tmp)):
            dest = Path(tmp)
            (dest / 'model').mkdir()
            (dest / 'model/mega.ckpt').touch()
            score_project.write(dest, torch.from_numpy(self.base['guitar']), self.base, '双轨')
            report = json.loads((dest / '解析.json').read_text())
            midi = mido.MidiFile(dest / '估算音符.mid')
            self.assertEqual(midi.type, 1)
            self.assertEqual([t.name for t in midi.tracks[1:]], list(self.extra))
            self.assertEqual(set(report['midiSources']), set(self.extra))
            self.assertEqual(len(set(report['midiSources'].values())), 2)
            for track, pitch in zip(midi.tracks[1:], [57, 64]):
                self.assertEqual([m.note for m in track if m.type == 'note_on'], [pitch])
                signal, sr = sf.read(dest / report['midiSources'][track.name])
                self.assertEqual(sr, split.SR)
                np.testing.assert_allclose(signal.T, self.extra[track.name], atol=1e-7)
