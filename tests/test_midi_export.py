"""对照录音秒坐标，独立解析 MIDI 事件与演奏控制。"""
from pathlib import Path
import tempfile
import unittest

import mido
import numpy as np

from analysis_audio import enrich_structure
from performance import controllers, review_points
from transcribe import bar_alignment, write_midi


class PerformanceTests(unittest.TestCase):
    def test_measured_bar_grid_keeps_absolute_performance(self):
        down = [.26, 2.24, 4.24, 6.24, 8.24, 10.24]
        beats = [round(a+(b-a)*n/4, 4) for a, b in zip(down, down[1:]) for n in range(4)]
        original = [[0., 120.1001], [4.74, 121.]]
        analysis = dict(beats=beats+[down[-1]], downbeats=down, tempoMap=original)
        enrich_structure(analysis, {}, 44100)
        grid = analysis['gridTempoMap']
        self.assertEqual(analysis['tempoMap'], [[0., 120.1001], [4.74, 121.]])
        self.assertIn(4.74, [sec for sec, rate in grid])
        shift, delay = bar_alignment(120, grid, [4, 4], .26)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'aligned.mid'
            notes = {'guitar': [[.1, .44, 69, 103], [8.252, .33, 66, 75]]}
            write_midi(path, notes, 120, tempo_map=grid, meter=[4, 4], shift=shift,
                       cues=[[s, str(j)] for j, s in enumerate(down, 1)])
            midi = mido.MidiFile(path)
            tick = 0
            for message in midi.tracks[0]:
                tick += message.time
                if message.type == 'marker':
                    self.assertAlmostEqual(tick, 3840*int(message.text), delta=1)
            sec, onsets = 0, []
            for message in midi:
                sec += message.time
                if message.type == 'note_on':
                    onsets.append(sec-delay)
            np.testing.assert_allclose(onsets, [.1, 8.252], atol=.0003)

    def test_repeats_only_flag_audible_differences(self):
        sr = 8000
        level = np.zeros((2, 16*sr))
        for sec in (0, 2, 8):
            level[:, sec*sr:sec*sr+sr//4] = .2
        notes = {'piano': [[0., .25, 60, 100], [2., .25, 64, 95]]}
        analysis = dict(cues=[[0., 'A 段'], [8., 'A 段（重复）']], downbeats=list(range(0, 17, 2)))
        points = review_points({'piano': level}, notes, sr, analysis)
        self.assertEqual(points, [[8., 'piano', '重复段演奏不同，核对变奏或漏音']])
        self.assertEqual(len(notes['piano']), 2)

    def test_controls_and_review(self):
        sr = 8000
        time = np.arange(3*sr) / sr
        tone = np.sin(2*np.pi*220*time)
        swell = tone * (.15+.7*time/3)
        parts = {'guitar': np.array([tone, .3*tone]), 'strings': np.tile(swell, (2, 1)),
                 'piano': np.stack([tone*(time<1.5), tone*(time>=1.5)]),
                 'bass': np.tile(tone, (2, 1)), 'kick': np.tile(tone, (2, 1))}
        notes = {k: [[0, 2.95, 57, 100]] for k in parts}
        notes['guitar'] = [[.01, 1, 57, 40]]
        controls = controllers(parts, notes, sr, ['bass'])
        self.assertNotIn('kick', controls)
        self.assertNotIn('bass', controls)
        self.assertLess(next(v for s, k, v in controls['guitar'] if k == 10), 64)
        self.assertEqual({k for s, k, v in controls['piano']}, {7})
        self.assertEqual(controls['strings'][-1], [2.95, 11, 127])
        self.assertTrue(any(k == 11 and v < 115 for s, k, v in controls['strings']))
        notes['strings'].append([.4, 1, 64, 60])
        self.assertFalse(any(k == 11 for s, k, v in controllers(parts, notes, sr, [])['strings']))
        flagged = review_points(parts, notes, sr, {})
        self.assertTrue(any(s == .01 and k == 'guitar' and '同音' in label for s, k, label in flagged))
        self.assertTrue(any(s > 1 and k == 'guitar' and '未记谱' in label for s, k, label in flagged))

    def test_shift_keeps_pickup_markers_and_tempo(self):
        bpm, tempo = 120, [[0, 120], [.5, 60], [2., 90]]
        meter = [3, 4]
        notes = {'guitar': [[.1, 1.2, 60, 100], [.25, .25, 64, 85], [1.5, .4, 65, 77]],
                 'kick': [[2.1, .12, 36, 115]]}
        controls = {'guitar': [[0, 10, 108], [.7, 11, 100], [1.3, 11, 127]]}
        bend = {'guitar': [[.1, 60, [[.1, 0], [.6, 120]]]]}
        shift, seconds = bar_alignment(bpm, tempo, meter, 1.5)
        self.assertEqual((shift, seconds), (960, .5))
        self.assertEqual(bar_alignment(120, [], [4, 4], 2.), (0, 0.))
        for delta, offset in [(0, 0.), (shift, seconds)]:
            with self.subTest(delta=delta), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'performance.mid'
                layout = {}
                write_midi(path, notes, bpm, meter=meter, tempo_map=tempo, cues=[[1.5, 'A 段']],
                           shift=delta, bends=bend, layout=layout, controls=controls)
                midi = mido.MidiFile(path, charset='utf-8')
                self.assertEqual(layout['guitar']['spare'], [1])
                self.assertEqual(layout['kick']['channel'], 9)
                self.assertFalse(any(msg.type == 'control_change' for msg in midi.tracks[2]))
                tick = 0
                for msg in midi.tracks[0]:
                    tick += msg.time
                    if msg.type == 'marker':
                        self.assertEqual(tick, 2*960+delta)
                        self.assertEqual(msg.text, 'A 段')
                clock, times = 0, {}
                for msg in midi:
                    clock += msg.time
                    if msg.type == 'note_on':
                        times[msg.note] = clock
                    if msg.type == 'time_signature':
                        self.assertEqual([msg.numerator, msg.denominator], meter)
                    if msg.type == 'pitchwheel' and msg.pitch:
                        self.assertAlmostEqual(clock, .6+offset, places=4)
                for p, onset in [(60, .1), (64, .25), (65, 1.5), (36, 2.1)]:
                    self.assertAlmostEqual(times[p], onset+offset, places=4)
                cc = [m for m in midi.tracks[1] if m.type == 'control_change']
                self.assertEqual({m.channel for m in cc if m.control == 10}, {0, 1})
                self.assertEqual(sum(m.control == 11 for m in cc), 4)

    def test_invalid_meter_controller_and_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'invalid.mid'
            for bad in [{'meter': [5, 7]}, {'cues': [[-1, '伪段落']]}, {'shift': -1},
                        {'controls': {'piano': [[.1, 11, 128]]}}]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    write_midi(path, {'piano': [[.1, .2, 60, 80]]}, 120, **bad)
            self.assertFalse(path.exists())
