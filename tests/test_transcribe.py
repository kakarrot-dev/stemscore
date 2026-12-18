"""运行 venv/bin/python -m unittest test_transcribe，使用本地模型与合成信号。"""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from drums import split_drums
from transcribe import transcribe, transcribe_drums, write_midi


def tone(hz, start, duration, sr=44100, total=5):
    t = np.arange(round(total * sr)) / sr
    phase = t * hz * 2 * np.pi
    y = .35 * np.sin(phase) + .17 * np.sin(2 * phase) + .08 * np.sin(3 * phase)
    y *= (t >= start) & (t < start + duration)
    return np.stack([y, y]).astype(np.float32)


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


if __name__ == "__main__":
    unittest.main()
