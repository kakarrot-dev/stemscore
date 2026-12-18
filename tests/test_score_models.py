"""离线校验可选模型接口，使用合成声部和官方事件格式。"""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from muscriptor import NoteEndEvent, NoteStartEvent
from muscriptor.events import ProgressEvent
from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES, get_group_program_map
import numpy as np

from score_models import BEAT_FILE, _TIMBRES, _recover, _review, _tempo_map, beat_grid, refine


def events(notes):
    yield ProgressEvent(0, 1)
    for i, (start, length, pitch, instrument) in enumerate(notes):
        onset = NoteStartEvent(pitch, start, i, instrument)
        yield onset
        yield NoteEndEvent(start + length, onset)
    yield ProgressEvent(1, 1)


class ScoreModelsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.beat = self.root / BEAT_FILE
        self.mu = self.root / "muscriptor-medium" / "model.safetensors"
        self.sr = 16000
        tone = np.sin(2 * np.pi * 220 * np.arange(2 * self.sr) / self.sr).astype("f")
        self.audio = np.stack([tone, -tone])

    def test_missing_and_invalid_weights(self):
        notes = {"guitar": [[0, 1, 57, 88]]}
        bends = {"guitar": [[0, 57, [[0, 0], [.5, 42]]]]}
        parts = {"guitar": self.audio}
        with patch("torch.hub.load_state_dict_from_url") as remote_beat, \
             patch("muscriptor.utils.download.hf_hub_download") as remote_mu:
            self.assertEqual(beat_grid(self.audio, self.sr, self.root), {})
            self.assertEqual(refine(parts, notes, bends, self.sr, self.root), (notes, bends))
            self.beat.write_bytes(b"bad")
            self.mu.parent.mkdir()
            self.mu.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                beat_grid(self.audio, self.sr, self.root)
            with self.assertRaisesRegex(ValueError, "校验失败"):
                refine(parts, notes, bends, self.sr, self.root)
            remote_beat.assert_not_called()
            remote_mu.assert_not_called()

    def test_review_separate_stems_and_keep_expression(self):
        guitar = [[.2, .65, 57, 80], [.22, .12, 69, 62], [.23, .08, 76, 29],
                  [.24, .12, 81, 80], [.35, .08, 69, 62], [1.5, .08, 75, 34]]
        notes = {"acoustic-guitar": guitar, "bass": guitar[:2], "other": guitar[:2]}
        bends = {"acoustic-guitar": [[.2, 57, [[.2, 0], [.4, 67]]], [.22, 69, [[.22, 8]]]]}
        self.mu.parent.mkdir()
        self.mu.write_bytes(b"local")
        with patch("score_models.MUSCRIPTOR_SHA", hashlib.sha256(b"local").hexdigest()), \
             patch("muscriptor.TranscriptionModel.load_model") as load:
            transcribe = load.return_value.transcribe
            transcribe.side_effect = [
                events([(.22, .62, 57, "acoustic_guitar"), (.23, .1, 76, "drums"),
                        (.25, .12, 81, "acoustic_guitar"), (.48, .2, 88, "voice")]),
                [],
            ]
            result, curves = refine({"acoustic-guitar": self.audio, "bass": self.audio},
                                    notes, bends, self.sr, self.root)
            load.assert_called_once_with(weights_path=self.mu)
            self.assertEqual(transcribe.call_count, 2)
            signal, rate = transcribe.call_args.args[0]
            np.testing.assert_array_equal(signal.numpy(), self.audio[0])
            self.assertEqual(rate, self.sr)
        self.assertEqual(result["acoustic-guitar"], guitar[:1] + guitar[3:])
        self.assertEqual(curves, {"acoustic-guitar": bends["acoustic-guitar"][:1]})
        self.assertEqual(result["bass"], guitar[:2])
        self.assertEqual(result["other"], guitar[:2])
        self.assertEqual(len(notes["acoustic-guitar"]), 6)
        self.assertEqual(len(bends["acoustic-guitar"]), 2)

    def test_only_refine_matching_instrument_with_repeated_evidence(self):
        groups = get_group_program_map("MT3_FULL_PLUS", "SINGLETON_GROUPS", is_mt3=True)
        for instrument, (_, program, _) in _TIMBRES.items():
            self.assertIn(program, groups[MT3_FULL_PLUS_GROUP_NAMES[instrument]])
        melody = [[.125 + .5 * i, .25, 57 + i, 85] for i in range(4)]
        clean = [(t, d, p, "clean_electric_guitar") for t, d, p, _ in melody]
        bass = [(t, d, p, "electric_bass") for t, d, p, _ in melody]
        # 同一批检测结果对不同录音类别有不同含义。仅记录充分吻合的候选。
        observations = {
            "electric-guitar": clean + [(.5, .125, 61, "distorted_electric_guitar")],
            "bass": bass,
            "acoustic-guitar": clean,
            "piano": [(t, d, p + 12, "acoustic_piano") for t, d, p, _ in melody],
            "saxophone": [(0, 1.5, 57, "tenor_sax")],
            "guitar": clean + [(.5, .5, 61, "distorted_electric_guitar")],
        }
        self.mu.parent.mkdir()
        self.mu.write_bytes(b"local")
        identities = {}
        with patch("score_models.MUSCRIPTOR_SHA", hashlib.sha256(b"local").hexdigest()), \
             patch("muscriptor.TranscriptionModel.load_model") as load:
            load.return_value.transcribe.side_effect = [events(v) for v in observations.values()]
            notes = dict.fromkeys(observations, melody)
            result, _ = refine(dict.fromkeys(notes, self.audio), notes, {}, self.sr, self.root,
                               identities=identities)
        self.assertEqual(result, notes)
        self.assertEqual(identities, {
            "electric-guitar": dict(name="清音电吉他", program=27,
                                    instrument="clean_electric_guitar", ratio=.889),
            "bass": dict(name="电贝斯", program=33, instrument="electric_bass", ratio=1.),
        })

    def test_tempo_changes_missing_beats_and_frame_jitter(self):
        self.assertEqual(_tempo_map([.25, .75, 1.25]), [])
        self.assertEqual(_tempo_map([.25, 3.25, 6.25, 9.25]), [])
        beats = np.arange(.24, 24., .5)
        beats[1::2] += .02
        beats = np.delete(beats, 10)
        tempo = _tempo_map(beats)
        self.assertEqual(len(tempo), 1)
        self.assertEqual(tempo[0][0], 0)
        self.assertAlmostEqual(tempo[0][1], 120, delta=.25)
        beats = np.arange(.25, 10, .5)
        beats[8] += .1
        self.assertEqual(_tempo_map(beats), [[0, 120]])
        beats = .25 + np.cumsum([0] + [.5] * 8 + [.12, .35, 1.1, .21, .75] + [.4] * 8)
        self.assertEqual(_tempo_map(beats), [[0, 120], [beats[13], 150]])
        beats = .25 + np.cumsum([0] + [.5] * 8 + [.75] * 8 + [.4] * 8)
        self.assertEqual(_tempo_map(beats), [[0, 120], [4.25, 80], [10.25, 150]])

    def test_one_to_one_agreement_requires_matching_duration(self):
        melody = [[.125 + .5 * i, .20, 57 + i, 85] for i in range(4)]
        observations = [(t, d, p, "acoustic_piano") for t, d, p, _ in melody]
        # 同一组事件即使被模型重复返回，也只有 0.8 秒的独立匹配证据。
        matches, identity, missing = _review("piano", melody, events(observations * 2), 3.)
        self.assertEqual(matches, {(n[0], n[2]) for n in melody})
        self.assertIsNone(identity)
        self.assertEqual(missing, [])
        wrong = [(t, .7, p, "acoustic_piano") for t, _, p, _ in melody]
        self.assertEqual(_review("piano", melody, events(wrong), 3.), (set(), None, []))
        close = [[.20, .08, 57, 85], [.27, .08, 57, 72]]
        one = [(.24, .08, 57, "acoustic_piano")]
        self.assertEqual(_review("piano", close, events(one), 1.)[0], {(.27, 57)})

    def test_restore_only_supported_isolated_notes_on_confirmed_instrument(self):
        notes = [[.125 + .5 * i, .25, 57 + i, 85] for i in range(4)]
        heard = notes + [[2.125, .25, 64, 90]]
        x = np.zeros(3 * self.sr, dtype="f")
        for t, d, pitch, _ in heard:
            hz = 440 * 2 ** ((pitch - 69) / 12)
            start = round(t * self.sr)
            y = np.sin(2 * np.pi * hz * np.arange(round(d * self.sr)) / self.sr)
            x[start:start+len(y)] = y
        predictions = [(t, d, p, "acoustic_piano") for t, d, p, _ in heard]
        predictions.extend([(2.125, .25, 64, "acoustic_piano"), (2.5, .25, 62, "acoustic_piano")])
        self.mu.parent.mkdir()
        self.mu.write_bytes(b"local")
        identities = {}
        with patch("score_models.MUSCRIPTOR_SHA", hashlib.sha256(b"local").hexdigest()), \
             patch("muscriptor.TranscriptionModel.load_model") as load:
            load.return_value.transcribe.return_value = events(predictions)
            output, curves = refine({"piano": np.stack([x, -x])}, {"piano": notes}, {},
                                    self.sr, self.root, identities=identities)
        self.assertEqual(output["piano"][:-1], notes)
        self.assertEqual(output["piano"][-1][:3], [2.125, .25, 64])
        self.assertTrue(1 <= output["piano"][-1][3] <= 127)
        self.assertEqual(identities["piano"]["recovered"], 1)
        self.assertEqual(curves, {})
        self.assertEqual(len(notes), 4)

    def test_no_recovery_from_sustain_harmonics_or_conflicting_notes(self):
        tone = self.audio[0]
        notes = [[.1, .4, 60, 90]]
        self.assertEqual(_recover(notes, [(.7, .3, 57)], tone, self.sr), [])
        phrase = tone.copy()
        phrase += .8 * np.sin(2 * np.pi * 440 * np.arange(len(tone)) / self.sr)
        phrase[:self.sr//4] = 0
        self.assertEqual(_recover(notes, [(.25, .3, 57)], phrase, self.sr), [])
        self.assertEqual(_recover([], [(.25, .3, 69)], phrase, self.sr), [])
        self.assertEqual(_recover([], [(.25, .3, 58)], phrase, self.sr), [])
        phrase[round(.35 * self.sr):] = 0
        self.assertEqual(_recover([], [(.25, .3, 57)], phrase, self.sr), [])

    def test_only_report_measured_beats(self):
        self.beat.write_bytes(b"local")
        with patch("score_models.BEAT_SHA", hashlib.sha256(b"local").hexdigest()), \
             patch("beat_this.inference.Audio2Beats") as load:
            tracker = load.return_value
            tracker.return_value = (np.array([-.25, .25, .75, 1.25, 1.75, 2.25]),
                                    np.array([.25, 1.31, 2.25]))
            result = beat_grid(self.audio, self.sr, self.root)
            self.assertEqual(result, dict(beats=[.25, .75, 1.25, 1.75], downbeats=[.25],
                                          tempoMap=[[0, 120]]))
            np.testing.assert_array_equal(tracker.call_args.args[0], self.audio[0])
            tracker.return_value = (np.array([]), np.array([.25]))
            self.assertEqual(beat_grid(self.audio, self.sr, self.root),
                             dict(beats=[], downbeats=[], tempoMap=[]))


if __name__ == "__main__":
    unittest.main()
