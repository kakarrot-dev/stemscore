"""运行 venv/bin/python -m unittest test_transcribe，使用本地模型与合成信号。"""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from drums import split_drums
from transcribe import (_candidates, _join_slides, transcribe, transcribe_drums,
                        transcribe_with_bends, write_midi)


def tone(hz, start, duration, sr=44100, total=5):
    t = np.arange(round(total * sr)) / sr
    if callable(hz):
        phase = np.cumsum(hz(t) * 2 * np.pi / sr)
    else:
        phase = t * hz * 2 * np.pi
    y = .35 * np.sin(phase) + .17 * np.sin(2 * phase) + .08 * np.sin(3 * phase)
    y *= (t >= start) & (t < start + duration)
    return np.stack([y, y]).astype(np.float32)


def render(notes, **options):
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        path = Path(tmp) / "notes.mid"
        bends = write_midi(path, notes, 120, **options)
        rest = path.read_bytes()[14:]
    tracks = []
    while rest:
        kind, size = struct.unpack(">4sI", rest[:8])
        if kind != b"MTrk":
            raise ValueError("无效的 MIDI 轨道")
        tracks.append(rest[8:8+size])
        rest = rest[8+size:]
    return tracks, bends


class TranscriptionTest(unittest.TestCase):
    def test_empty_and_invalid(self):
        silence = np.zeros((2, 44100), dtype=np.float32)
        self.assertEqual(transcribe({"guitar": silence, "piano": silence[:, :0]}),
                         {"guitar": [], "piano": [], "bass": [], "vocals": []})
        self.assertEqual(transcribe_drums({"kick": silence}),
                         {"kick": [], "snare": [], "hats": []})
        with self.assertRaises(ValueError):
            transcribe({"bass": silence[0]})
        with self.assertRaises(ValueError):
            transcribe({"guitar": silence}, sr=0)
        silence[0, 0] = np.nan
        with self.assertRaises(ValueError):
            transcribe({"piano": silence})

    def test_onset_and_duration_across_windows(self):
        for sr in (44100, 48000):
            with self.subTest(sr=sr):
                x = tone(440, .84, 3.77, sr)
                x[1] *= -1
                notes = transcribe({"guitar": x}, sr=sr)["guitar"]
                self.assertEqual(len(notes), 1)
                start, duration, pitch, velocity = notes[0]
                self.assertAlmostEqual(start, .84, delta=.04)
                self.assertAlmostEqual(duration, 3.77, delta=.06)
                self.assertEqual(pitch, 69)
                self.assertTrue(1 <= velocity <= 127)

    def test_chord_bass_and_repeated_notes(self):
        notes = transcribe({
            "piano": tone(440, .3, .8) + tone(329.63, .3, .8),
            "vocals": tone(330, .2, .8) + tone(330, 1.16, .8),
            "bass": tone(41.2, 1.65, .81),
        })
        self.assertEqual(sorted(n[2] for n in notes["piano"]), [64, 69])
        self.assertEqual([n[2] for n in notes["vocals"]], [64, 64])
        self.assertAlmostEqual(notes["vocals"][1][0], 1.16, delta=.04)
        self.assertEqual([n[2] for n in notes["bass"]], [28])
        self.assertAlmostEqual(notes["bass"][0][0], 1.65, delta=.06)

    def test_corrupt_model_is_rejected(self):
        with patch("transcribe.SHA256", "invalid"), self.assertRaisesRegex(ValueError, "校验失败"):
            transcribe({"guitar": tone(330, .2, .8)})

    def test_chord_velocity_tracks_each_pitch_and_preserves_phase(self):
        for sr in (44100, 48000):
            with self.subTest(sr=sr):
                chord = tone(440, .2, .7, sr, total=1) + .25 * tone(330, .2, .7, sr, total=1)
                chord[1] *= -1
                notes, _ = transcribe_with_bends({"acoustic-piano": chord}, sr)
                velocities = {pitch: velocity for _, _, pitch, velocity in notes["acoustic-piano"]}
                self.assertEqual(set(velocities), {64, 69})
                self.assertAlmostEqual(velocities[64] / velocities[69], .5, delta=.1)

    def test_short_plucks_and_bass_need_matching_attacks_and_contours(self):
        strength = np.zeros((88, 32))
        attacks = np.zeros_like(strength)
        contours = np.zeros((32, 264), dtype=np.uint8)
        levels = np.ones(32)
        for index, frame, length in ((39, 1, 4), (14, 9, 5), (39, 17, 4), (39, 25, 4)):
            strength[index, frame:frame+length] = .39
            attacks[index, frame] = {9: .59, 17: .38}.get(frame, .88)
            if frame != 25:
                contours[frame:frame+length, index*3+1] = 90
        for key, expected in (("electric-guitar", [[1, 5, 60]]), ("piano", [[1, 5, 60]]),
                              ("double-bass", [[9, 14, 35]]), ("vocals", [])):
            with self.subTest(key=key):
                notes = _candidates(strength, attacks, levels, contours, key == "vocals", key=key)
                self.assertEqual([note[:3] for note in notes], expected)

    def test_restrike_on_sustained_chord_checks_each_pitch(self):
        strength = np.zeros((88, 32))
        strength[[43, 48]] = .8
        attacks = np.zeros_like(strength)
        attacks[[43, 48], 16] = [.69, .71]
        audio = tone(440, 0, .4) + .22 * tone(330, 0, .4) + .65 * tone(330, .186, .2)
        notes = _candidates(strength, attacks, np.ones(32), np.zeros((32, 264)), False,
                            key="piano", audio=audio, sr=44100)
        self.assertEqual([n[:3] for n in notes], [[0, 16, 64], [0, 32, 69], [16, 32, 64]])

    def test_rising_attack_does_not_split_a_bass_note_from_its_prering(self):
        strength = np.zeros((88, 32))
        strength[15] = np.minimum(.85, .31 + .045 * np.arange(32))
        attacks = np.zeros_like(strength)
        attacks[15, 7] = .82
        levels = np.ones(32)
        levels[:7] = .005
        notes = _candidates(strength, attacks, levels, np.zeros((32, 264)), False, key="bass")
        self.assertEqual([n[:3] for n in notes], [[7, 32, 36]])

    def test_slide_ends_when_same_key_is_rearticulated(self):
        attacks = np.zeros((88, 64))
        attacks[53 - 21, 24] = .95
        contour = np.zeros((64, 264), dtype=np.uint8)
        contour[:, 3 * (53 - 21)] = 180
        candidates = [[0, 21, 53, 90], [15, 38, 52, 75], [24, 42, 53, 80]]
        self.assertEqual(_join_slides(candidates, attacks, contour),
                         [[0, 24, 53, 90], [24, 42, 53, 80]])

    def test_contours_follow_a_slide_and_vibrato(self):
        for target in (90, -100, 200):
            with self.subTest(cents=target):
                def frequency(t):
                    return 440 * np.exp2(np.clip((t - .5) * 2, 0, 1) * target / 1200)

                notes, bends = transcribe_with_bends({"lead": tone(frequency, .2, 1.2, total=1.6)})
                self.assertEqual(len(notes["lead"]), 1)
                start, duration, pitch, _ = notes["lead"][0]
                self.assertEqual(pitch, 69)
                self.assertAlmostEqual(duration, 1.2, delta=.04)
                self.assertEqual(len(bends["lead"]), 1)
                time, key, curve = bends["lead"][0]
                self.assertEqual((time, key), (start, pitch))
                self.assertEqual(curve[0][0], start)
                self.assertAlmostEqual(curve[0][1], 0, delta=15)
                self.assertAlmostEqual(curve[-1][1], target, delta=20)
                self.assertTrue(all(a[0] < b[0] < start + duration for a, b in zip(curve, curve[1:])))
        vibrato = tone(lambda t: 440 * np.exp2(65 * np.sin(t * 10 * np.pi) / 1200),
                       .2, 1.2, total=1.6)
        notes, bends = transcribe_with_bends({"strings": vibrato})
        self.assertEqual(len(notes["strings"]), 1)
        cents = [v for _, v in bends["strings"][0][2]]
        self.assertLess(min(cents), -35)
        self.assertGreater(max(cents), 35)

    def test_straight_notes_dynamics_and_close_harmony(self):
        a = tone(440, .2, 1.2, total=1.6)
        notes, bends = transcribe_with_bends({
            "solo": .25 * tone(440, .2, .55) + tone(440, 1.2, .55),
            "duet": a + tone(466.16, .2, 1.2, total=1.6),
            "step": tone(lambda t: 440 * np.exp2((t > .8) / 12), .2, 1.2, total=1.6),
            "quiet": np.zeros_like(a), "drums": a, "snare": a,
        })
        self.assertEqual(set(notes), {"solo", "duet", "step", "quiet"})
        self.assertEqual(notes["quiet"], [])
        quiet, loud = notes["solo"]
        self.assertLess(quiet[3], .7 * loud[3])
        self.assertEqual(sorted(n[2] for n in notes["duet"]), [69, 70])
        self.assertEqual([n[2] for n in notes["step"]], [69, 70])
        self.assertEqual(bends, {})

    def test_vocal_and_piano_variants_share_their_parent_rules(self):
        vibrato = tone(lambda t: 440 * np.exp2(40 * np.sin(t * 10 * np.pi) / 1200),
                       .2, 1.2, total=1.6)
        vocals = {"vocals", "lead-vocal", "back-vocal"}
        pianos = {"piano", "digital-piano", "acoustic-piano"}
        notes, bends = transcribe_with_bends(dict.fromkeys(vocals | pianos, vibrato))
        self.assertEqual(set(bends), vocals)
        for key in vocals:
            self.assertEqual(len(notes[key]), 1)
            self.assertEqual(bends[key], bends["vocals"])
        for key in pianos:
            self.assertEqual(notes[key], notes["piano"])

    def test_weak_third_harmonic_and_independent_upper_note(self):
        hz = 440 * 2 ** (9 / 12)
        solo = tone(hz, .2, 1.2, total=1.6)
        additional = tone(3 * hz, .2, 1.2, total=1.6)
        notes, _ = transcribe_with_bends({"solo": solo, "duet": solo + additional})
        self.assertEqual([n[2] for n in notes["solo"]], [78])
        self.assertEqual(sorted(n[2] for n in notes["duet"]), [78, 97])

    def test_drum_leakage_and_partial_frames(self):
        x = np.zeros((2, 44117), np.float32)
        t = np.arange(4410) / 44100
        for i in (0, 8820, 22050):
            x[:, i:i+4410] = .8 * np.sin(2 * np.pi * 60 * t) * np.exp(-35 * t)
        notes = transcribe_drums(split_drums(x))
        self.assertEqual([n[0] for n in notes["kick"]], [0, .2, .5])
        self.assertEqual([n[2] for n in notes["kick"]], [36, 36, 36])
        self.assertFalse(notes["hats"] or notes["snare"])
        notes = transcribe_drums({"snare": x, "hats": x})
        self.assertEqual([n[2] for n in notes["snare"]], [38] * 3)
        self.assertEqual([n[2] for n in notes["hats"]], [42] * 3)

    def test_simultaneous_drums_and_partial_guides(self):
        sr = 44100
        t = np.arange(round(.24 * sr)) / sr

        def wave(hz):
            return np.sin(2 * np.pi * hz * t)

        wires = sum(wave(f) for f in (850, 1200, 1550, 2380, 3290, 4330, 5700, 6800)) / 3
        sounds = {
            "kick": .65 * wave(65) * np.exp(-30*t) + .35 * wave(2500) * np.exp(-390*t),
            "snare": .47 * wave(145) * np.exp(-24*t) + .25 * wires * np.exp(-13*t),
            "hats": .22 * (wave(9470) + wave(12712)) * np.exp(-36*t),
        }
        # 有独奏、两两叠奏，也有跨分块边界的三件同时敲击。
        expected = {"kick": [.1, 1.1, 1.45, 2.1, 3.0],
                    "snare": [.4, 1.1, 1.45, 1.75, 2.4, 3.0],
                    "hats": [.7, 1.1, 1.75, 2.1, 2.485, 3.0]}
        sources = {}
        for key, stamps in expected.items():
            audio = np.zeros((2, round(3.4 * sr)), np.float32)
            for stamp in stamps:
                start = round(stamp * sr)
                audio[:, start:start+len(t)] += sounds[key]
            sources[key] = audio
        mix = sum(sources.values())
        snare_only = slice(round(.39 * sr), round(.65 * sr))
        baseline = split_drums(mix)
        for estimates in (None, {"snare": sources["snare"]}, sources):
            with self.subTest(guides=list(estimates or {})):
                parts = split_drums(mix, estimates=estimates) if estimates else baseline
                np.testing.assert_allclose(sum(parts.values()), mix, atol=2e-7)
                if estimates:
                    # 军鼓单击不再被大量分配给底鼓。
                    self.assertLess(np.linalg.norm(parts["kick"][:, snare_only]),
                                    .1 * np.linalg.norm(baseline["kick"][:, snare_only]))
                notes = transcribe_drums(parts)
                for key, stamps in expected.items():
                    np.testing.assert_allclose([n[0] for n in notes[key]], stamps, atol=.015)
        with self.assertRaises(ValueError):
            split_drums(mix, estimates={"kick": mix[:, :-1]})
        with self.assertRaises(ValueError):
            split_drums(mix, estimates={"snare": np.full_like(mix, np.nan)})

    def test_snare_tail_transfer_does_not_trigger_hat(self):
        t = np.arange(44100) / 44100
        u = np.maximum(t - .1, 0)
        wires = .2 * np.sin(2*np.pi*7100*u) * np.exp(-8*u)
        snare = .4 * np.sin(2*np.pi*165*u) * np.exp(-20*u) + wires
        spill = .24 * wires * np.clip((u - .055) / .01, 0, 1)
        v = np.maximum(t - .28, 0)
        hat = .13 * np.sin(2*np.pi*11050*v) * np.exp(-35*v)
        notes = transcribe_drums({"snare": np.tile(snare - spill, (2, 1)),
                                 "hats": np.tile(hat + spill, (2, 1))})
        self.assertEqual([n[0] for n in notes["snare"]], [.1])
        self.assertEqual([n[0] for n in notes["hats"]], [.28])

    def test_guided_drums_and_fast_roll_preserve_three_listening_tracks(self):
        sr = 44100
        guides = {}
        t = np.arange(round(.28 * sr)) / sr
        for name, hz, stamp, decay in [
                ("toms", 80, .1, 22), ("toms", 142, .4, 22), ("toms", 225, .7, 22),
                ("congas", 160, 1., 22), ("congas", 310, 1.3, 22),
                ("tambourine", 8000, 1.6, 22), ("hats", 10200, 1.9, 22),
                ("hats", 11000, 2.2, 8), ("snare", 186, 2.5, 50), ("snare", 186, 2.56, 50)]:
            sample = round(sr * stamp)
            audio = guides.setdefault(name, np.zeros((2, 3*sr), dtype=np.float32))
            audio[:, sample:sample+len(t)] += .4 * np.sin(2*np.pi*hz*t) * np.exp(-decay*t)
        mix = sum(guides.values())
        parts = split_drums(mix, estimates=guides)
        np.testing.assert_allclose(sum(parts.values()), mix, atol=1e-6)
        notes = transcribe_drums(parts, estimates=guides)
        self.assertEqual(set(notes), {"kick", "snare", "hats"})
        self.assertFalse(notes["kick"])
        self.assertEqual([n[2] for n in notes["snare"]], [41, 45, 48, 64, 63, 38, 38])
        self.assertEqual([n[0] for n in notes["snare"]][-2:], [2.5, 2.56])
        self.assertEqual([n[2] for n in notes["hats"]], [54, 42, 46])
        tracks, _ = render(notes)
        for pitch in (41, 45, 48, 64, 63, 38, 54, 42, 46):
            self.assertIn(bytes([0x99, pitch]), b"".join(tracks))

    def test_ambiguous_drum_guides_do_not_invent_classes_or_onsets(self):
        t = np.arange(4410) / 44100
        hit = np.sin(2*np.pi*170*t) * np.exp(-70*t)
        snare = np.tile(np.r_[hit, .06 * hit, hit * 0], (2, 1))
        guide = np.tile(np.r_[hit, .06 * hit, hit], (2, 1))
        parts = {"snare": snare}
        self.assertEqual(len(transcribe_drums(parts)["snare"]), 1)
        for keys in (("percussion",), ("snare", "toms"), ("congas", "toms")):
            notes = transcribe_drums(parts, estimates=dict.fromkeys(keys, guide))
            self.assertEqual([(n[0], n[2]) for n in notes["snare"]], [(0., 38), (.1, 38)])
        with self.assertRaises(ValueError):
            transcribe_drums(parts, estimates={"toms": snare[:, :-1]})
        hat = np.tile(np.sin(2*np.pi*8300*t) * np.exp(-35*t), (2, 1))
        notes = transcribe_drums({"hats": hat}, estimates={"percussion": hat, "tambourine": .6 * hat})
        self.assertEqual([n[2] for n in notes["hats"]], [42])

    def test_snare_resonance_needs_an_independent_kick_peak(self):
        t = np.arange(8820) / 44100
        ring = np.sin(2*np.pi*129*t) * np.exp(-25*t)
        low = np.sin(2*np.pi*70*t) * np.exp(-25*t)
        gap = np.zeros(4410)
        # 两次军鼓都有低频串音，只有第二次叠加了真实底鼓。
        snare = np.tile(np.r_[ring, gap, ring], (2, 1))
        kick = np.tile(np.r_[.25*ring, gap, .25*ring + .4*low], (2, 1))
        notes = transcribe_drums({"snare": snare, "kick": kick})
        self.assertEqual([n[0] for n in notes["snare"]], [0., .3])
        self.assertEqual([n[0] for n in notes["kick"]], [.3])

    def test_drum_retriggers_match_midi_lengths(self):
        t = np.arange(4410) / 44100
        hits = np.tile(np.sin(2*np.pi*70*t) * np.exp(-12*t), (2, 3))
        for key, pitch in (("kick", 36), ("snare", 38), ("hats", 42)):
            with self.subTest(key=key):
                notes = transcribe_drums({key: hits})
                self.assertEqual([n[:3] for n in notes[key]], [[s, .1, pitch] for s in (0, .1, .2)])
                tracks, _ = render({key: notes[key]})
                # 120 BPM 时每击 192 ticks，同键再敲时先关旧音。
                off = bytes([0x81, 0x40, 0x89, pitch, 0])
                self.assertEqual(tracks[1].count(off), 3)
                self.assertEqual(tracks[1].count(off + bytes([0, 0x99, pitch])), 2)

    def test_midi_timing_and_retrigger(self):
        notes = {"guitar": [[.5, 1, 60, 97], [1, .25, 60, 80]],
                 "piano": [], "kick": [[.5, .25, 36, 99]]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "notes.mid"
            with self.assertRaises(ValueError):
                write_midi(path, notes, 0)
            write_midi(path, notes, 120)
            midi = path.read_bytes()
        self.assertEqual(struct.unpack(">4sIHHH", midi[:14]), (b"MThd", 6, 1, 4, 960))
        tracks = []
        rest = midi[14:]
        while rest:
            kind, size = struct.unpack(">4sI", rest[:8])
            self.assertEqual(kind, b"MTrk")
            tracks.append(rest[8:8+size])
            self.assertTrue(tracks[-1].endswith(b"\x00\xff\x2f\x00"))
            rest = rest[8+size:]
        self.assertEqual(len(tracks), 4)
        self.assertIn(bytes.fromhex("ff 51 03 07 a1 20"), tracks[0])
        # 120 BPM，0.5 s = 960 ticks (87 40)，0.25 s = 480 ticks (83 60)。
        self.assertIn(bytes.fromhex("87 40 90 3c 61 87 40 80 3c 00 00 90 3c 50 83 60 80 3c 00"), tracks[1])
        self.assertIn(b"piano", tracks[2])
        self.assertIn(bytes.fromhex("87 40 99 24 63 83 60 89 24 00"), tracks[3])

    def test_tempo_map_keeps_absolute_time(self):
        tracks, bends = render({"lead": [[.251, 1.749, 60, 90]]},
                               tempo_map=[[0, 120], [.5, 60], [1.5, 150]], programs={"lead": 40})
        self.assertEqual(len(tracks), 2)
        self.assertEqual(bends, {})
        self.assertEqual(tracks[0], bytes.fromhex("00 ff 51 03 07 a1 20 87 40 ff 51 03 0f 42 40 "
                                                  "87 40 ff 51 03 06 1a 80 00 ff 2f 00"))
        # .251 秒落在 tick 482，2 秒落在 tick 3120，跨过两个变速点。
        self.assertIn(bytes.fromhex("00 c0 28 83 62 90 3c 5a 94 4e 80 3c 00"), tracks[1])
        for invalid in ([[1, 120]], [[0, 0]], [[0, 125], [0, 90]], [[0, 90], [float("nan"), 120]]):
            with self.subTest(tempo_map=invalid), self.assertRaises(ValueError):
                render({}, tempo_map=invalid)

    def test_polyphonic_bends_are_isolated_and_reset(self):
        notes = {"strings": [[0, 1, 60, 95], [.25, .5, 64, 88], [.5, .5, 67, 90]],
                 "kick": [[0, .1, 36, 99]]}
        curves = {"strings": [[.25, 64, [[.25, 0], [.5, 100]]], [.5, 67, [[.5, -100]]]]}
        tracks, actual = render(notes, programs={"strings": 48}, bends=curves)
        self.assertEqual(actual, curves)
        self.assertIn(b"strings", tracks[1])
        for channel in (0, 1, 2):
            self.assertIn(bytes([192 | channel, 48]), tracks[1])
        self.assertIn(bytes.fromhex("90 3c 5f"), tracks[1])
        self.assertNotIn(b"\xe0", tracks[1])
        self.assertIn(bytes.fromhex("e1 00 40 00 91 40 58"), tracks[1])
        self.assertIn(bytes.fromhex("e1 00 60"), tracks[1])
        self.assertIn(bytes.fromhex("e2 00 20 00 92 43 5a"), tracks[1])
        self.assertIn(bytes.fromhex("81 40 00 00 e1 00 40"), tracks[1])
        self.assertIn(bytes.fromhex("82 43 00 00 e2 00 40"), tracks[1])
        self.assertIn(bytes.fromhex("99 24 63"), tracks[2])

    def test_retrigger_clips_bend_and_resets_before_note_on(self):
        notes = {"lead": [[0, 1, 60, 95], [.5, .5, 60, 90]]}
        tracks, actual = render(notes, bends={"lead": [[0, 60, [[.25, 100], [.5, 150], [.6, 175]]]]})
        self.assertEqual(actual, {"lead": [[0, 60, [[.25, 100]]]]})
        self.assertIn(bytes.fromhex("80 3c 00 00 e0 00 40 00 90 3c 5a"), tracks[1])
        for bad in (float("nan"), 201):
            with self.assertRaises(ValueError):
                render(notes, bends={"lead": [[0, 60, [[0, bad]]]]})

    def test_port_overflow_keeps_notes_without_unsafe_bends(self):
        notes = {f"part{i}": [[0, 1, 60, 90]] for i in range(16)}
        notes["part2"].append([.2, .2, 67, 77])
        curves = {k: [[0, 60, [[.25, 100]]]] for k in notes}
        tracks, actual = render(notes, bends=curves)
        self.assertEqual(len(tracks), 17)
        self.assertEqual(set(actual), set(notes) - {"part0", "part2", "part15"})
        for i, track in enumerate(tracks[1:]):
            self.assertIn(bytes([255, 33, 1, i // 15]), track)
            channel = i % 15 + (i % 15 >= 9)
            self.assertIn(bytes([144 | channel, 60, 90]), track)
        self.assertIn(bytes.fromhex("92 43 4d"), tracks[3])


if __name__ == "__main__":
    unittest.main()
