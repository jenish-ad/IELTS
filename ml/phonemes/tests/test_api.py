"""phonemes.analyze(): dispatch on the expected text and one result shape for both paths (no model loaded)."""

import json
import unittest
from unittest import mock

import numpy as np
import phonemes
from phonemes import api, free, speech

SCORES = {"total": 74.0, "accuracy": 80.7, "fluency": 78.8, "prosodic": 76.7}
QUALITY = {"duration": 2.1, "level_db": -20.0, "clipping_ratio": 0.0, "snr_db": 40.0, "issues": []}
KEYS = {"mode", "expected_text", "score", "scores", "transcribe", "language", "duration", "words", "words_with_errors",
        "unclear_words", "extra", "alignment", "phoneme_error_rate", "word_error_rate", "segments", "speech_duration",
        "audio_quality", "reliable", "reasons"}
WORD_KEYS = {"word", "position", "start", "end", "expected", "heard", "confidence", "mispronounced", "unclear", "missing",
             "guessed", "phones"}


def read_result():
    words = [
        {"position": 0, "word": "hello", "expected": ["h", "ə", "l", "oʊ"], "actual": ["h", "ə", "l", "oʊ"],
         "start": 0.1, "end": 0.5, "confidence": 0.02, "mispronounced": False,
         "phones": [{"expected": "h", "heard": "h", "confidence": 0.01, "start": 0.1, "end": 0.2}]},
        {"position": 1, "word": "world", "expected": ["w", "ɚ", "l", "d"], "actual": ["w", "ɔ", "l"],
         "start": 0.6, "end": 1.0, "confidence": 0.81, "mispronounced": True, "missing_confidence": 0.1,
         "phones": [{"expected": "ɚ", "heard": "ɔ", "confidence": 0.9, "start": 0.7, "end": 0.8}]},
    ]
    return {
        "score": 74.0, "scores": SCORES, "formula_score": 80.0, "transcribe": "HELLO WORLD", "language": "en",
        "differences": {"words": words, "words_with_errors": ["world"], "errors": [], "extra": [],
                        "alignment": {"reliable": True, "sentence_probability": 0.97, "log_likelihood_per_phone": -0.3,
                                      "plausible_phone_ratio": 0.9},
                        "phoneme_error_rate": 0.25, "word_error_rate": 0.0},
        "audio_quality": QUALITY, "reliable": True, "reasons": [],
    }


def free_result():
    return {
        "mode": "free", "score": 70.7, "scores": SCORES, "transcribe": "hello world", "language": "en",
        "duration": 2.1, "speech_duration": 1.8,
        "words": [{"word": "hello", "start": 0.1, "end": 0.5, "confidence": 0.1, "unclear": False,
                   "expected": "həloʊ", "heard": "həloʊ"},
                  {"word": "world", "start": 0.6, "end": 1.0, "confidence": 0.7, "unclear": True,
                   "expected": "wɚld", "heard": "wɔl"}],
        "unclear_words": ["world"], "segments": [{"start": 0.0, "end": 2.1, "transcribe": "hello world", "scores": SCORES}],
        "audio_quality": QUALITY, "reliable": False, "reasons": ["less than 3 s of speech"],
    }


class TestDispatch(unittest.TestCase):

    def test_text_selects_the_read_path_and_blank_text_the_free_path(self):
        with mock.patch.object(speech, "compare_audio_with_text", return_value=read_result()) as read, \
                mock.patch.object(free, "assess", return_value=free_result()) as spoken:
            self.assertEqual(phonemes.analyze(np.zeros(100), "hello world")["mode"], "read")
            self.assertEqual(phonemes.analyze(np.zeros(100))["mode"], "free")
            self.assertEqual(phonemes.analyze(np.zeros(100), "   ")["mode"], "free")
        read.assert_called_once()
        self.assertEqual(read.call_args.args[1], "hello world")
        self.assertFalse(read.call_args.kwargs["prosody"])
        self.assertEqual(spoken.call_count, 2)

    def test_stereo_is_refused(self):
        with self.assertRaises(ValueError):
            phonemes.analyze(np.zeros((2, 100)))


class TestShape(unittest.TestCase):

    def test_read(self):
        with mock.patch.object(speech, "compare_audio_with_text", return_value=read_result()):
            result = phonemes.analyze(np.zeros(100), " hello world ")
        self.assertEqual(set(result), KEYS)
        self.assertEqual(result["expected_text"], "hello world")
        self.assertEqual(result["scores"], SCORES)
        self.assertEqual(result["words_with_errors"], ["world"])
        self.assertEqual(result["alignment"]["sentence_probability"], 0.97)
        world = result["words"][1]
        self.assertEqual(set(world), WORD_KEYS)
        self.assertEqual((world["expected"], world["heard"]), ("wɚld", "wɔl"))
        self.assertTrue(world["mispronounced"])
        self.assertFalse(world["missing"])
        self.assertEqual(world["phones"][0]["heard"], "ɔ")
        json.dumps(result)

    def test_free(self):
        with mock.patch.object(free, "assess", return_value=free_result()):
            result = phonemes.analyze(np.zeros(100))
        self.assertEqual(set(result), KEYS)
        self.assertIsNone(result["expected_text"])
        self.assertEqual(result["unclear_words"], ["world"])
        self.assertEqual([w["position"] for w in result["words"]], [0, 1])
        self.assertTrue(result["words"][1]["unclear"])
        self.assertEqual(set(result["words"][1]), WORD_KEYS)
        self.assertFalse(result["reliable"])
        self.assertEqual(result["speech_duration"], 1.8)
        json.dumps(result)

    def test_read_too_short_to_align_lists_every_word_from_the_rule_path(self):
        fallback = read_result()
        error = {"position": 1, "word": "world", "expected": "wɚld", "actual": "wɔ", "actual_word": "",
                 "phone_distance": 2, "confidence": 1.0,
                 "phones": [{"expected": "ɚ", "heard": "ɔ", "confidence": 1.0}]}
        fallback["differences"] = {"words_with_errors": ["world"], "errors": [error], "phoneme_error_rate": 0.5,
                                   "word_error_rate": 0.5}
        fallback["scores"] = None
        with mock.patch.object(speech, "compare_audio_with_text", return_value=fallback):
            result = phonemes.analyze(np.zeros(100), "hello world")
        self.assertIsNone(result["scores"])
        self.assertIsNone(result["alignment"])
        self.assertEqual([w["word"] for w in result["words"]], ["hello", "world"])
        hello, world = result["words"]
        self.assertFalse(hello["mispronounced"])
        self.assertIsNone(hello["start"])
        self.assertTrue(world["mispronounced"])
        self.assertEqual(world["heard"], "wɔ")
        self.assertIsNone(world["phones"][0]["start"])


class TestLoadModels(unittest.TestCase):

    def test_loads_everything_once_on_the_given_device(self):
        targets = ["phonemes.api.speech._load_models", "phonemes.api.phones._load_model", "phonemes.api.phones.phone_vocab"]
        patchers = [mock.patch(t) for t in targets]
        mocks = [p.start() for p in patchers]
        for p in patchers:
            self.addCleanup(p.stop)
        with mock.patch.object(api, "set_device") as set_device:
            phonemes.load_models(device="cpu")
        set_device.assert_called_once_with("cpu")
        for m in mocks:
            m.assert_called_once()
        self.assertTrue(phonemes.models_loaded())


class TestGivenTranscript(unittest.TestCase):
    TRANSCRIPT = {"text": "Hello, world.", "words": [{"word": "Hello,", "start": 0.1, "end": 0.5},
                                                     {"word": "world.", "start": 0.6, "end": 1.0}]}

    def test_read_path_gets_the_text(self):
        with mock.patch.object(speech, "compare_audio_with_text", return_value=read_result()) as read:
            phonemes.analyze(np.zeros(100), "hello world", transcript=self.TRANSCRIPT)
        self.assertEqual(read.call_args.kwargs["transcript"], "Hello, world.")

    def test_free_path_gets_the_words(self):
        with mock.patch.object(free, "assess", return_value=free_result()) as spoken:
            phonemes.analyze(np.zeros(100), transcript=self.TRANSCRIPT)
        self.assertEqual(spoken.call_args.kwargs["words"], self.TRANSCRIPT["words"])

    def test_without_transcript_nothing_is_given(self):
        with mock.patch.object(free, "assess", return_value=free_result()) as spoken:
            phonemes.analyze(np.zeros(100))
        self.assertIsNone(spoken.call_args.kwargs["words"])

    def test_given_text_replaces_the_word_recognizer(self):
        with mock.patch.object(speech, "transcribe") as transcribe, \
                mock.patch.object(speech.phones, "recognize_phones"), \
                mock.patch.object(speech.phones, "compare_phones",
                                  return_value=({"errors": [], "words_with_errors": [], "phone_error_rate": 0.0,
                                                 "expected_phones": [], "heard_phones": [],
                                                 "heard_phones_confidence": []}, None)):
            result = speech.compare_audio_with_text(np.zeros(16000, dtype=np.float32), "hello world",
                                                    prosody=False, transcript="Hello, world.")
        transcribe.assert_not_called()
        self.assertEqual(result["transcribe"], "Hello, world.")
        self.assertEqual(result["differences"]["word_error_rate"], 0.0)


class TestLoadWithoutTranscription(unittest.TestCase):

    def test_word_recognizer_is_left_out(self):
        targets = ["phonemes.api.speech._load_models", "phonemes.api.phones._load_model", "phonemes.api.phones.phone_vocab"]
        patchers = [mock.patch(t) for t in targets]
        load_asr, load_phones, _ = [p.start() for p in patchers]
        for p in patchers:
            self.addCleanup(p.stop)
        with mock.patch.object(api, "set_device"):
            phonemes.load_models(device="cpu", transcription=False)
        load_asr.assert_not_called()
        load_phones.assert_called_once()
