"""先分人声，再定轨。每个环节均采用可直接比对的合成录音。"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

import instruments
import split
import score_project
from track_plan import plan_tracks


def tone(hz):
    t = np.arange(2 * split.SR) / split.SR
    return np.tile(.1 * np.sin(2 * np.pi * hz * t), (2, 1)).astype('f')


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.keys, self.voice = tone(220), tone(330)
        self.parts = {k: np.zeros_like(self.keys) for k in list(split.labels)[:6]}

    def test_only_vocal_reference_receives_original_mix(self):
        self.parts.update(piano=self.keys.copy(), vocals=self.voice.copy())
        x = torch.from_numpy(self.keys + self.voice)
        backing = self.keys.copy()
        with tempfile.TemporaryDirectory() as folder, patch('split.ROOT', Path(folder)), \
                patch('split.prepare_sources', return_value=(backing, 'vocal-and-instrumental')), \
                patch('split.extract_candidates', side_effect=[{'vocal': self.voice}, {}, {}]) as model, \
                patch('split.finish_mix') as finish, patch('split.export_mix'), \
                contextlib.redirect_stdout(io.StringIO()):
            (split.ROOT/'model').mkdir()
            (split.ROOT/'model/mega.ckpt').touch()
            split.write(split.ROOT/'result', x, self.parts, 'test')
        reference, instruments_only, singers = model.call_args_list
        self.assertTrue(reference.kwargs['reference'])
        self.assertIs(reference.args[0], x)
        self.assertFalse(instruments_only.kwargs.get('reference', False))
        self.assertFalse(instruments_only.kwargs['drum_heads'])
        np.testing.assert_array_equal(instruments_only.args[0].numpy(), self.keys)
        self.assertIs(finish.call_args.args[-1], self.voice)
        self.assertTrue(singers.kwargs['vocals'])
        self.assertFalse(singers.kwargs.get('reference', False))
        np.testing.assert_array_equal(singers.args[0].numpy(), self.voice)

    def test_corrected_vocals_split_without_layering_master(self):
        harmony = .5 * tone(494)
        rest = .02 * tone(181)
        music = self.keys.copy()
        full = self.voice + harmony + rest
        x = torch.from_numpy(music + full)
        self.parts.update(piano=music + rest, vocals=self.voice + harmony)
        backing = self.parts['piano'].copy()

        def correct(parts, tracks, backing, guide):
            parts['vocals'] += rest
            parts['piano'] -= rest
            backing -= rest

        def candidates(audio, *args, **options):
            if options.get('vocals'):
                np.testing.assert_array_equal(audio.numpy(), full)
                return {'lead-vocal': self.voice, 'back-vocal': harmony}
            return {}

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            dest = Path(tmp)
            with patch('split.prepare_sources', return_value=(backing, 'vocal-and-instrumental')), \
                    patch('split.finish_mix', side_effect=correct), \
                    patch('split.extract_candidates', side_effect=candidates):
                split.write(dest, x, self.parts, '合唱')
            page = (dest/'分轨试听.html').read_text()
            data = json.loads(page.split('const data=', 1)[1].split(';\n', 1)[0])
            tracks = {t['id']: t for t in data['tracks']}
            self.assertNotIn('vocals', tracks)
            voices = {k: sf.read(dest/t['file'])[0].T for k, t in tracks.items() if t['family'] == 'vocals'}
            self.assertEqual(set(voices), {'lead-vocal', 'back-vocal', 'vocal-remainder'})
            self.assertEqual(tracks['vocal-remainder']['role'], 'residual')
            for key, audio in voices.items():
                self.assertGreaterEqual(int(tracks[key]['file'][:2]), 7)
                self.assertEqual(tracks[key]['activity'], split.activity(audio, None))
            master = sf.read(dest/'06 人声.flac')[0].T
            np.testing.assert_allclose(master, full * data['gain'], atol=1e-6)
            np.testing.assert_allclose(sum(voices.values()), master, atol=1e-6)
            visible = sum(sf.read(dest/t['file'])[0].T for t in data['tracks'])
            np.testing.assert_allclose(visible, x.numpy() * data['gain'], atol=1e-6)

    def test_voice_only_exports_full_master_and_only_singer_parts_in_player(self):
        voices = {'lead-vocal': self.voice, 'back-vocal': .6*self.keys}
        self.parts['vocals'] = sum(voices.values())
        x = torch.from_numpy(self.parts['vocals'])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch('split.extract_candidates', return_value=voices) as extract:
            dest = Path(tmp)
            split.write(dest, x, self.parts, '纯人声')
            extract.assert_called_once()
            self.assertTrue(extract.call_args.kwargs['vocals'])
            self.assertFalse((dest/'伴奏.flac').exists())
            raw = (dest/'分轨试听.html').read_text().split('const data=', 1)[1].split(';\n', 1)[0]
            data = json.loads(raw)
            self.assertIsNone(data['backing'])
            self.assertEqual({t['id'] for t in data['tracks']}, set(voices))
            self.assertTrue(all(t['family'] == 'vocals' for t in data['tracks']))
            children = sum(sf.read(dest/t['file'])[0] for t in data['tracks'])
            master = sf.read(dest/'06 人声.flac')[0]
            np.testing.assert_allclose(children, master, atol=1e-6)
            np.testing.assert_allclose(master, x.numpy().T * data['gain'], atol=1e-6)

    def test_write_skips_drum_heads_for_inaudible_bleed(self):
        self.parts.update(piano=self.keys.copy(), drums=.001*self.voice)
        backing = self.keys + self.parts['drums']
        with tempfile.TemporaryDirectory() as tmp, patch('split.ROOT', Path(tmp)), \
                patch('split.prepare_sources', return_value=(backing, 'instrumental')), \
                patch('split.extract_candidates', return_value={}) as model, \
                patch('split.export_mix'), contextlib.redirect_stdout(io.StringIO()):
            (split.ROOT/'model').mkdir()
            (split.ROOT/'model/mega.ckpt').touch()
            split.write(split.ROOT/'result', torch.from_numpy(backing), self.parts, '弱串音')
        model.assert_called_once()
        self.assertFalse(model.call_args.kwargs['drum_heads'])

    def test_write_exports_five_drum_parts_without_layering_the_full_kit(self):
        # 每类先单独敲一次，再分组同时敲，单独段用于验证录音和轨名的对应关系。
        sr = split.SR
        t = np.arange(round(.15*sr))/sr
        envelope = np.minimum(1., t/.002)*np.exp(-24*t)
        noise = np.random.default_rng(735).normal(size=t.size)
        hits = {
            'kick': ('kick', '底鼓', (.06, 1.08, 1.70), .0, .32*np.sin(2*np.pi*(55*t+.65*(1-np.exp(-95*t))))),
            'snare': ('snare', '军鼓', (.26, 1.30, 1.70), -.2, .18*np.sin(2*np.pi*195*t)+.07*noise),
            'toms': ('toms', '通鼓', (.46, 1.30, 1.52), .4, .26*np.sin(2*np.pi*134*t)),
            'hats': ('hh', '踩镲', (.66, 1.08, 1.52), -.5,
                     .07*sum(np.sin(2*np.pi*f*t) for f in (7853, 9841, 12650))),
            'percussion': ('congas', '其他打击乐', (.86, 1.52, 1.70), .55, .2*np.sin(2*np.pi*355*t)),
        }
        guides = {}
        for head, _, times, pan, body in hits.values():
            y = guides[head] = np.zeros_like(self.keys)
            for start in times:
                i = round(start*sr)
                y[:, i:i+t.size] += body * envelope * np.sqrt([[1-pan], [1+pan]])
        drums = sum(guides.values())
        self.parts.update(drums=drums.copy(), piano=self.keys.copy(), vocals=self.voice.copy())
        backing = self.keys + drums
        mix = torch.from_numpy(backing + self.voice)
        raw = {'acoustic-piano': self.keys.copy(), **{k: y.copy() for k, y in guides.items()}}
        finish_mix = split.finish_mix

        def check_candidates(audio, *args, **options):
            if options.get('vocals'):
                np.testing.assert_array_equal(audio.numpy(), self.parts['vocals'])
                return {}
            self.assertFalse(options.get('vocals', False))
            if options.get('reference'):
                self.assertIs(audio, mix)
                self.assertFalse(options.get('drum_heads', False))
                return {'vocal': self.voice}
            # 在校正原地更新伴奏前核对实际送入模型的录音。
            np.testing.assert_array_equal(audio.numpy(), backing)
            self.assertEqual(options['drum_heads'], {'kick', 'snare', 'toms', 'hh', 'congas', 'tambourine'})
            return raw

        def check_finish(parts, tracks, music, guide):
            self.assertIs(guide, self.voice)
            self.assertTrue(hits.keys().isdisjoint(tracks))
            np.testing.assert_array_equal(tracks['drums'][1], drums)
            return finish_mix(parts, tracks, music, guide)

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root, dest = Path(tmp), Path(tmp)/'result'
            dest.mkdir()
            (root/'model').mkdir()
            (root/'model/mega.ckpt').touch()
            (root/'player.html').write_bytes((split.ROOT/'player.html').read_bytes())
            with patch('split.ROOT', root), \
                    patch('split.prepare_sources', return_value=(backing.copy(), 'vocal-and-instrumental')), \
                    patch('split.extract_candidates', side_effect=check_candidates) as model, \
                    patch('split.refine_groups', wraps=split.refine_groups) as refine, \
                    patch('split.select', wraps=split.select) as select, \
                    patch('split.finish_mix', side_effect=check_finish) as finish:
                split.write(dest, mix, self.parts, '鼓件')
            reference, instrumental, singing = model.call_args_list
            self.assertTrue(reference.kwargs['reference'])
            self.assertFalse(instrumental.kwargs.get('reference', False))
            self.assertTrue(singing.kwargs['vocals'])
            for stage in (refine, select):
                stage.assert_called_once()
                self.assertEqual(set(stage.call_args.args[0]), {'acoustic-piano'})
            finish.assert_called_once()

            page = (dest/'分轨试听.html').read_text()
            data = json.loads(page.split('const data=', 1)[1].split(';\n', 1)[0])
            tracks = {track['id']: track for track in data['tracks']}
            self.assertEqual(len(tracks), len(data['tracks']))
            self.assertNotIn('drums', tracks)
            self.assertEqual({k for k, v in tracks.items() if v['family'] == 'drums'}, set(hits))

            def read(name):
                info = sf.info(dest/name)
                self.assertEqual((info.frames, info.samplerate, info.channels, info.subtype),
                                 (mix.shape[-1], sr, 2, 'PCM_24'))
                return sf.read(dest/name)[0].T

            base = [read(name) for name in ('01 吉他.flac', '02 钢琴.flac', '03 贝斯.flac',
                                             '04 完整鼓组.flac', '05 其他伴奏.flac', '06 人声.flac')]
            decoded = {k: read(v['file']) for k, v in tracks.items()}
            for key, (head, label, times, _, _) in hits.items():
                self.assertEqual(tracks[key]['label'], label)
                self.assertGreater(int(tracks[key]['file'][:2]), 6)
                start = round(times[0]*sr)
                region = slice(start, start+t.size)
                target = guides[head][:, region]*data['gain']
                self.assertGreater(np.vdot(decoded[key][:, region], target), .7*np.vdot(target, target))
            music = read(data['backing']['file'])
            np.testing.assert_allclose(base[3], drums*data['gain'], atol=1e-6)
            np.testing.assert_allclose(sum(decoded[k] for k in hits), base[3], atol=1e-6)
            np.testing.assert_allclose(sum(base[:5]), music, atol=1e-6)
            np.testing.assert_allclose(sum(y for k, y in decoded.items() if k != 'vocals'), music, atol=1e-6)
            np.testing.assert_allclose(sum(base), mix.numpy()*data['gain'], atol=1e-6)
            np.testing.assert_allclose(sum(decoded.values()), mix.numpy()*data['gain'], atol=1e-6)

    def test_correction_keeps_parent_and_visible_tracks_in_sync_without_remainder(self):
        guitar = tone(900) + .08*self.voice
        self.parts.update(guitar=guitar.copy(), piano=self.keys + .08*self.voice,
                          drums=tone(4000), bass=tone(82), vocals=self.voice.copy())
        backing = sum(y for k, y in self.parts.items() if k != 'vocals')
        mix = backing + self.voice
        tracks = {k: ('', self.parts[k]) for k in ('piano', 'drums', 'bass', 'vocals')}
        tracks['acoustic-guitar'] = ('木吉他', guitar)
        split.finish_mix(self.parts, tracks, backing, self.voice)
        self.assertGreater(np.linalg.norm(self.parts['vocals'] - self.voice), .1)
        np.testing.assert_array_equal(self.parts['guitar'], guitar)
        np.testing.assert_array_equal(self.parts['drums'], tone(4000))
        np.testing.assert_array_equal(self.parts['bass'], tone(82))
        np.testing.assert_allclose(sum(self.parts.values()), mix, atol=1.e-7)
        np.testing.assert_allclose(sum(y for _, y in tracks.values()), mix, atol=1.e-7)
        np.testing.assert_allclose(backing + self.parts['vocals'], mix, atol=1.e-7)

    def test_two_pass_routes_only_backing_to_instruments_and_only_voice_to_singers(self):
        x = torch.from_numpy(self.keys + self.voice)
        second = self.parts.copy()
        second.update(piano=.95*self.keys, vocals=.05*self.keys)
        self.parts.update(piano=self.keys+.1*self.voice, vocals=.9*self.voice)
        with patch('split.clean_accompaniment', return_value=self.keys), \
                patch('split.separate', return_value=second) as model, contextlib.redirect_stdout(io.StringIO()):
            backing, route = split.prepare_sources(x, self.parts)
        self.assertEqual(route, 'vocal-and-instrumental')
        model.assert_called_once()
        np.testing.assert_array_equal(model.call_args.args[0].numpy(), self.keys)
        self.assertTrue(model.call_args.kwargs['backing'])
        np.testing.assert_allclose(sum(v for k, v in self.parts.items() if k != 'vocals'), backing, atol=2e-8)
        np.testing.assert_allclose(sum(self.parts.values()), x.numpy(), atol=2e-8)
        with patch('instruments.extract_candidates', return_value={}) as extract:
            instruments.separate_instruments(torch.from_numpy(backing), self.parts, None, None, lambda *_: None)
        music, singing = extract.call_args_list
        self.assertFalse(music.kwargs.get('vocals', False))
        self.assertTrue(singing.kwargs['vocals'])
        np.testing.assert_array_equal(music.args[0].numpy(), self.keys)
        np.testing.assert_allclose(singing.args[0].numpy(), self.voice, atol=2e-8)

    def test_instrumental_and_unaccompanied_skip_empty_branch(self):
        for key, route in [('piano', 'instrumental'), ('vocals', 'voice')]:
            with self.subTest(key=key), patch('split.separate') as model, \
                    patch('instruments.extract_candidates', return_value={}) as extract:
                parts = dict(self.parts, **{key: self.keys})
                backing, kind = split.prepare_sources(torch.from_numpy(self.keys), parts)
                self.assertEqual(kind, route)
                model.assert_not_called()
                np.testing.assert_array_equal(backing + parts['vocals'], self.keys)
                instruments.separate_instruments(torch.from_numpy(backing), parts, None, None, lambda *_: None)
                extract.assert_called_once()
                self.assertEqual(extract.call_args.kwargs.get('vocals', False), route == 'voice')
                np.testing.assert_array_equal(extract.call_args.args[0].numpy(), self.keys)

    def test_family_refinement_keeps_the_original_sum_and_rejects_unrelated_sound(self):
        self.parts.update(piano=.75*self.keys, other=.25*self.keys)
        candidates = {'acoustic-piano': self.keys, 'digital-piano': .2*self.keys}
        self.assertFalse(instruments.refine_groups({'acoustic-piano': self.voice}, self.parts))
        self.assertEqual(instruments.refine_groups(candidates, self.parts), {'piano': ['acoustic-piano']})
        np.testing.assert_array_equal(self.parts['piano'], self.keys)
        self.assertFalse(np.shares_memory(self.keys, self.parts['piano']))
        np.testing.assert_allclose(sum(self.parts.values()), self.keys, atol=2e-8)
        self.assertFalse(instruments.refine_groups({'acoustic-piano': .8*self.keys}, self.parts))

    def test_copied_section_is_checked_before_muting_and_real_solo_survives(self):
        # 两个候选是同一录音，父轨在中间出现归属交替，结尾另有真正的独奏。
        section = self.keys.copy()
        section[:, -split.SR//5:] = .3*self.voice[:, -split.SR//5:]
        self.parts['guitar'] = self.keys.copy()
        self.parts['other'] = section.copy()
        self.parts['guitar'][:, split.SR:split.SR+split.SR//5] = 0
        self.parts['other'][:, :split.SR] = 0
        chosen = instruments.select({'acoustic-guitar': self.keys, 'strings': section}, self.parts)
        self.assertFalse(chosen['strings'][:, :-split.SR//5].any())
        self.assertTrue(chosen['strings'][:, -split.SR//5:].any())

    def plan(self, family, candidates):
        self.parts[family] = sum(candidates.values())
        signals = split.signal_levels(self.parts, split.SR)
        return plan_tracks(self.parts, candidates, signals, split.labels, split.SR)

    def test_one_continuous_keyboard_despite_alternating_labels(self):
        mask = (np.arange(self.keys.shape[1]) // (split.SR//5)) % 2 == 0
        extra, plan, evidence = self.plan('piano', {'acoustic-piano': self.keys*mask,
                                                   'digital-piano': self.keys*~mask})
        self.assertFalse(extra)
        self.assertEqual([t['label'] for t in plan if t['role'] == 'part'], ['键盘'])
        self.assertEqual({e['assignedTo'] for e in evidence.values()}, {'piano'})
        self.assertEqual([t['id'] for t in plan], list(split.labels))

    def test_one_partial_piano_does_not_create_a_second_piano(self):
        self.parts['piano'] = self.keys
        fragment = self.keys.copy()
        fragment[:, split.SR//2:] = 0
        extra, plan, evidence = plan_tracks(self.parts, {'acoustic-piano': fragment},
                                            split.signal_levels(self.parts, split.SR), split.labels, split.SR)
        self.assertFalse(extra)
        self.assertEqual([t['id'] for t in plan if t['role'] == 'part'], ['piano'])
        self.assertEqual(evidence['acoustic-piano']['assignedTo'], 'piano')

    def test_harmony_remains_a_recording_without_detected_notes(self):
        candidates = {'lead-vocal': self.voice, 'back-vocal': self.keys}
        extra, plan, _ = self.plan('vocals', candidates)
        self.assertEqual([t['id'] for t in plan if t['role'] == 'part'], list(candidates))
        info = dict(signals=split.signal_levels(self.parts, split.SR), trackPlan=plan, models=[], warnings=[])
        with tempfile.TemporaryDirectory() as folder, patch('score_project.transcribe_with_bends',
                return_value=({'vocals': [], 'lead-vocal': [], 'back-vocal': []}, {})):
            notes, _, _ = score_project.score(self.parts, extra, info, Path(folder))
        self.assertFalse(notes)
        self.assertIs(self.parts['back-vocal'], self.keys)
        self.assertIn('未检出', info['attribution']['back-vocal']['review'])

    def test_one_bass_and_folded_drums(self):
        self.parts['drums'] = self.voice
        extra, plan, _ = self.plan('bass', {'double-bass': self.keys})
        self.assertFalse(extra)
        self.assertEqual([t['id'] for t in plan if t['role'] == 'part'], ['bass', 'drums'])
        self.assertEqual([t['id'] for t in plan if t['role'] == 'drum'], ['kick', 'snare', 'hats'])

    def test_mixer_never_layers_parents_and_children(self):
        guitar = self.keys + self.voice
        synth, ambience, singer = tone(770), tone(111)*.03, tone(555)
        self.parts.update(guitar=guitar, other=synth+ambience, vocals=singer)
        backing = guitar + synth + ambience
        clipped = self.keys.copy()
        clipped[:, :split.SR//5] = 0
        candidates = {'acoustic-guitar': clipped, 'electric-guitar': self.voice, 'synth': synth}
        tracks = split.mix_tracks(self.parts, candidates, backing)
        self.assertEqual(set(tracks), {'vocals', 'acoustic-guitar', 'electric-guitar', 'synth', 'remainder'})
        self.assertIs(tracks.pop('vocals')[1], singer)
        np.testing.assert_allclose(sum(y for _, y in tracks.values()), backing, atol=1e-7)
        np.testing.assert_allclose(tracks['remainder'][1], ambience, atol=1e-7)

    def test_overestimated_organ_does_not_leave_an_inverted_copy(self):
        self.parts['other'] = self.keys.copy()
        candidates = instruments.select({'organ': 2*self.keys}, self.parts)
        tracks = split.mix_tracks(self.parts, candidates, self.keys)
        self.assertEqual(set(tracks), {'organ'})
        np.testing.assert_allclose(tracks['organ'][1], self.keys, atol=1e-7)

    def test_weak_delayed_duplicate_with_an_underestimated_main_track(self):
        self.parts['other'] = self.keys
        delayed = .15*np.pad(self.keys[:, :-44], ((0, 0), (44, 0)))
        chosen = instruments.select({'organ': .65*self.keys, 'synth': delayed}, self.parts)
        self.assertEqual(list(chosen), ['organ'])

    def test_section_and_member_remain_audible_after_planning(self):
        self.parts['other'] = self.keys
        solo = self.keys.copy()
        solo[:, split.SR:] *= .3
        chosen = instruments.select({'strings': self.keys, 'violin': solo}, self.parts)
        tracks = split.mix_tracks(self.parts, chosen, self.keys)
        for key, region in [('violin', slice(0, 40000)), ('strings', slice(-40000, None))]:
            np.testing.assert_allclose(tracks[key][1][:, region], self.keys[:, region], atol=1e-7)
        np.testing.assert_allclose(sum(y for _, y in tracks.values()), self.keys, atol=1e-7)

    def test_weak_base_tracks_are_not_charged_to_other(self):
        drums, bass = self.keys*.001, self.voice*.0005
        self.parts.update(other=tone(700), drums=drums, bass=bass)
        backing = self.parts['other'] + drums + bass
        tracks = split.mix_tracks(self.parts, {}, backing)
        np.testing.assert_array_equal(tracks['remainder'][1], self.parts['other'])
        np.testing.assert_array_equal(tracks['faint'][1], drums+bass)
        np.testing.assert_allclose(sum(y for _, y in tracks.values()), backing, atol=1e-7)

    def test_unison_survives_selection_and_recording_export(self):
        piano = self.keys + .12*tone(440)
        electric = self.keys + .85*tone(440)
        self.parts['piano'] = backing = piano+electric
        raw = {'acoustic-piano': piano, 'digital-piano': electric}
        instruments.refine_groups(raw, self.parts)
        tracks = split.mix_tracks(self.parts, instruments.select(raw, self.parts), backing)
        self.assertEqual(set(tracks), set(raw))
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            split.export_mix(root, torch.from_numpy(backing), self.parts, '齐奏', tracks, backing)
            page = (root/'分轨试听.html').read_text()
            data = json.loads(page.split('const data=', 1)[1].split(';\n', 1)[0])
            self.assertEqual(len(data['tracks']), 2)
            decoded = []
            for track in data['tracks']:
                self.assertEqual((track['family'], track['role']), ('piano', 'part'))
                y, sr = sf.read(root/track['file'])
                self.assertEqual(sr, split.SR)
                self.assertLess(np.linalg.norm(y.T-raw[track['id']]*data['gain']),
                                .06*np.linalg.norm(raw[track['id']]))
                decoded.append(y)
            np.testing.assert_allclose(sum(decoded), sf.read(root/'02 钢琴.flac')[0], atol=1e-6)

    def test_missing_release_does_not_steal_a_new_instrument(self):
        t = np.arange(self.keys.shape[1])/split.SR
        held = ((self.keys + .32*tone(440))*np.exp(-5*np.maximum(t-1.5, 0))).astype('f')
        electric = tone(370)+.57*tone(740)
        tail = (t >= 1.65) & (t < 1.95)
        for continues, added in ((True, False), (True, True), (False, True)):
            with self.subTest(continues=continues, added=added):
                acoustic = held*(t < 1.6)
                other = .5*tone(610)*(t >= 1.6)*added
                backing = (held if continues else acoustic) + electric + other
                self.parts['guitar'] = backing.copy()
                candidates = {'acoustic-guitar': acoustic, 'electric-guitar': electric}
                tracks = split.mix_tracks(self.parts, candidates, backing)
                split.finish_mix(self.parts, tracks, backing, None)
                wood = tracks['acoustic-guitar'][1]
                lead = tracks['electric-guitar'][1]
                target = held if continues else acoustic
                self.assertLess(np.linalg.norm((wood-target)[:, tail]), .1*np.linalg.norm(held[:, tail]))
                self.assertLess(np.linalg.norm((lead-electric)[:, tail]), .02*np.linalg.norm(electric[:, tail]))
                if added:
                    residual = tracks['guitar-remainder'][1]
                    self.assertLess(np.linalg.norm((residual-other)[:, tail]), .1*np.linalg.norm(other[:, tail]))
                np.testing.assert_allclose(sum(y for _, y in tracks.values()), backing, atol=2e-7)

    def test_release_crossfades_at_the_cut_and_at_the_tracking_limit(self):
        t = np.arange(self.keys.shape[1])/split.SR
        held = (tone(227)*np.exp(-np.maximum(t-1.1, 0))).astype('f')
        lead = tone(370)
        self.parts['guitar'] = held+lead
        raw = {'acoustic-guitar': held*(t < 1.2), 'electric-guitar': lead}
        tracks = split.mix_tracks(self.parts, instruments.select(raw, self.parts), self.parts['guitar'])
        audio = tracks['acoustic-guitar'][1]
        for seconds in (1.2, 1.8):
            cut = round(seconds*split.SR)
            self.assertLess(np.abs(audio[:, cut]-audio[:, cut-1]).max(), .004)
        middle = (t > 1.24) & (t < 1.74)
        self.assertLess(np.linalg.norm((audio-held)[:, middle]), .08*np.linalg.norm(held[:, middle]))
        np.testing.assert_allclose(sum(y for _, y in tracks.values()), self.parts['guitar'], atol=2e-7)

    def test_last_phrase_is_not_assigned_by_majority_coverage(self):
        cut = round(1.6*split.SR)
        held = self.keys.copy()
        held[1] *= .05
        held[:, cut:] = 0
        for new in (tone(240), -self.keys, self.keys[::-1]*[[.05], [1.]]):
            new = new.astype('f')
            new[:, :cut] = 0
            self.parts['guitar'] = held+new
            tracks = split.mix_tracks(self.parts, {'electric-guitar': held}, self.parts['guitar'])
            self.assertLess(np.linalg.norm(tracks['electric-guitar'][1][:, cut:]), .1*np.linalg.norm(new))
            np.testing.assert_allclose(tracks['electric-guitar'][1]+tracks['guitar-remainder'][1],
                                       self.parts['guitar'], atol=2e-7)

    def test_group_remainder_voice_correction_affects_its_own_parent_only(self):
        guitar = self.keys.copy()
        guitar[:, split.SR:] = 0
        singer = self.voice.copy()
        residue = .08*singer + .4*tone(760)
        residue[:, :split.SR] = 0
        self.parts.update(guitar=guitar+residue, vocals=singer.copy(), other=tone(1200))
        backing = self.parts['guitar'] + self.parts['other']
        original = backing+singer
        tracks = split.mix_tracks(self.parts, {'electric-guitar': guitar}, backing)
        split.finish_mix(self.parts, tracks, backing, singer)
        rest = tracks['guitar-remainder'][1]
        self.assertLess(abs((rest*singer).sum()), .15*abs((residue*singer).sum()))
        np.testing.assert_array_equal(self.parts['other'], tone(1200))
        np.testing.assert_allclose(self.parts['guitar'], tracks['electric-guitar'][1]+rest, atol=1e-7)
        np.testing.assert_allclose(sum(self.parts.values()), original, atol=2e-7)
        np.testing.assert_allclose(sum(y for _, y in tracks.values()), original, atol=2e-7)
