"""用已知收音和包络的自制立体声音频核对 MIDI 演奏控制。"""
from pathlib import Path
import tempfile
import unittest

import mido
import numpy as np

from performance import bass_program, controllers
from transcribe import write_midi


class ControllerTests(unittest.TestCase):
    sr = 8000
    time = np.arange(2 * sr) / sr

    def chord(self, pitches=(60, 64), stops=(1.04, 1.04)):
        notes, signal = [], np.zeros_like(self.time)
        for i, (pitch, stop) in enumerate(zip(pitches, stops)):
            notes.append([.2, .48 + i * .02, pitch, 80])
            hz = 440 * 2**((pitch - 69) / 12)
            gain = .3 * np.exp(-.5*self.time) * (self.time >= .2)
            gain *= np.clip((stop + .02 - self.time) / .04, 0, 1)
            signal += gain * np.sin(2*np.pi*hz*self.time)
        # 左右声道反相，直接混单声道会误判为静音。
        return notes, np.stack([signal, -signal])

    def controls(self, notes, audio, key='piano', residual=()):
        return controllers({key: audio}, {key: notes}, self.sr, residual).get(key, [])

    def test_bass_needs_repeated_low_decays_and_a_dark_spectrum(self):
        notes = [[i, .8, 36, 80] for i in range(12)]
        t = self.time[:self.sr]
        f0 = 440 * 2**((36-69)/12)
        tone = .3 * np.sin(2*np.pi*f0*t)
        decay = np.exp(-1.3*t)

        def stereo(sound):
            return np.tile(np.stack([sound, -sound]), len(notes))

        plucked = stereo(tone * decay)
        self.assertEqual(bass_program(plucked, notes, self.sr), 32)
        self.assertEqual(bass_program(plucked, notes[:5], self.sr), 43)
        self.assertEqual(bass_program(plucked, notes[:1] * 12, self.sr), 43)
        self.assertEqual(bass_program(plucked, [[i, .8, 28, 80] for i in range(12)], self.sr), 43)
        for name, signal in {
            'swell': tone * (t + .2), 'steady': tone, 'silence': np.zeros_like(tone),
            'cut': tone * (t < .4), 'faint': tone * decay * .00001,
            'bright': (tone + .02*np.sin(2*np.pi*1200*t)) * decay,
            'high-centroid': (tone + .2*np.sin(2*np.pi*400*t)) * decay,
        }.items():
            with self.subTest(name=name):
                self.assertEqual(bass_program(stereo(signal), notes, self.sr), 43)

    def test_sustain_follows_recorded_release_without_changing_key_durations(self):
        notes, sound = self.chord()
        later, second = self.chord(stops=(.92, .96))
        notes += [[start + 2, *rest] for start, *rest in later]
        audio = np.concatenate([sound, second], axis=1)
        for key in ('piano', 'acoustic-piano', 'digital-piano'):
            controls = self.controls(notes, audio, key)
            self.assertEqual([x[1:] for x in controls], [[64, 127], [64, 0]] * 2)
            np.testing.assert_allclose([x[0] for x in controls], [.65, 1.04, 2.65, 2.92], atol=.045)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pedal.mid'
            write_midi(path, {'piano': notes}, 120, controls={'piano': controls})
            clock, releases, pedals = 0, [], []
            for msg in mido.MidiFile(path):
                clock += msg.time
                if msg.type == 'note_off':
                    releases.append(clock)
                if msg.type == 'control_change' and msg.control == 64:
                    pedals.append([clock, msg.control, msg.value])
            np.testing.assert_allclose(releases, [.68, .70, 2.68, 2.70], atol=.0003)
            np.testing.assert_allclose(pedals, controls, atol=.0003)

    def test_uncertain_tails_and_channel_conflicts_give_no_pedal(self):
        for pitches, stops in [
                ((60,), (1.04,)), ((60, 72), (1.04, 1.04)), ((36, 37), (1.04, 1.04)),
                ((60, 64), (.68, .70)), ((60, 64), (1.04, .70)),
                ((60, 64), (1.04, 1.35)), ((60, 64), (2.4, 2.4))]:
            with self.subTest(pitches=pitches, stops=stops):
                self.assertEqual(self.controls(*self.chord(pitches, stops)), [])
        notes, sound = self.chord()
        self.assertEqual(self.controls(notes, sound, 'acoustic-guitar'), [])
        self.assertEqual(self.controls(notes, sound, residual=['piano']), [])
        self.assertEqual(self.controls(notes, sound[:, :self.sr]), [])
        # 旧键复击，或踏板会连带延长没有证据的其他音。
        for event in ([.8, .24, 60, 87], [.81, .08, 73, 42]):
            self.assertEqual(self.controls(notes + [event], sound), [])

    def test_expression_follows_the_held_pitch_and_ignores_bleed(self):
        note = [[0., 1.95, 57, 90]]
        tone = np.sin(2*np.pi*220*self.time)
        swell = (.1 + .2*self.time) * tone
        events = self.controls(note, np.stack([swell, -swell]), 'strings')
        self.assertEqual(events[0][:2], [0., 11])
        self.assertLess(events[0][2], 115)
        self.assertEqual(events[-1], [1.95, 11, 127])
        bleed = .12*tone + .3*self.time*np.sin(2*np.pi*350*self.time)
        self.assertEqual(self.controls(note, np.stack([bleed, -bleed]), 'strings'), [])
