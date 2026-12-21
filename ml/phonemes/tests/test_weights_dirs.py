import os
import tempfile
import unittest
from unittest import mock

from phonemes import gop


class TestWeightsDirs(unittest.TestCase):

    def test_shipped_weights_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PHONEMES_WEIGHTS_DIR", None)
            self.assertEqual(gop.weights_dirs(), [gop.WEIGHTS_DIR])
            self.assertEqual(os.path.dirname(gop.find_model("word_mdd")), gop.WEIGHTS_DIR)

    def test_recognizer_weights_first_then_shipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "word_mdd_en.json"), "w").close()
            with mock.patch.dict(os.environ, {"PHONEMES_WEIGHTS_DIR": tmp}):
                self.assertEqual(gop.find_model("word_mdd"), os.path.join(tmp, "word_mdd_en.json"))
                # never retrained: still the shipped one
                self.assertEqual(os.path.dirname(gop.find_model("word_missing")), gop.WEIGHTS_DIR)


if __name__ == "__main__":
    unittest.main()
