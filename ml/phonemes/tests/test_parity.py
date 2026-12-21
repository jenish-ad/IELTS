"""Same scores as the reference implementation on assets/developer1.flac.

Needs the two Wav2Vec2 checkpoints (about 2.4 GB, downloaded on first run), so it only runs with
``PHONEMES_MODEL_TESTS=1``. The expected values were produced by the reference implementation (1.1.0) on CPU
(``compare_audio_with_text(..., acoustic=False)`` and ``free.assess``).
"""

import os
import unittest

ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "developer1.flac")
TEXT = "hello I am a developer"
READ_SCORES = {"total": 74.0, "accuracy": 80.7, "fluency": 78.8, "prosodic": 76.7}
FREE_SCORES = {"total": 70.7, "accuracy": 76.1, "fluency": 74.8, "prosodic": 71.8}


@unittest.skipUnless(os.environ.get("PHONEMES_MODEL_TESTS") == "1", "set PHONEMES_MODEL_TESTS=1 to run with the models")
class TestParity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import phonemes
        from phonemes.audio import load

        phonemes.load_models(device="cpu")
        cls.waveform = load(ASSET)
        cls.analyze = staticmethod(phonemes.analyze)

    def test_read_sentence(self):
        result = self.analyze(self.waveform, TEXT)
        self.assertEqual(result["scores"], READ_SCORES)
        self.assertEqual(result["words_with_errors"], [])
        self.assertTrue(result["reliable"])
        self.assertEqual([w["word"] for w in result["words"]], ["hello", "i", "am", "a", "developer"])

    def test_free_speech(self):
        result = self.analyze(self.waveform)
        self.assertEqual(result["scores"], FREE_SCORES)
        self.assertEqual(result["transcribe"], "hallo i am a divrobe")
