import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
import train_recognizer as tr


def word(phones, *mispronunciations):
    return {"phones": phones, "mispronunciations": [
        {"index": i, "canonical-phone": phones[i].rstrip("012") if i < len(phones) else "S", "pronounced-phone": p} for i, p in mispronunciations]}


# A small recognizer vocabulary: blank first, as in the checkpoint.
VOCAB = ("<pad>", "<s>", "</s>", "<unk>", "ð", "ə", "ʌ", "ɪ", "iː", "s", "z", "t", "θ", "ɹ", "ɡ", "eɪ", "f", "m")


class TestHeardArpabet(unittest.TestCase):

    def test_no_mispronunciation_keeps_canonical(self):
        self.assertEqual(tr.heard_arpabet(word(["DH", "AH0"])), ["DH", "AH0"])

    def test_substitution_takes_canonical_stress(self):
        self.assertEqual(tr.heard_arpabet(word(["TH", "IY0", "M"], (1, "AH"))), ["TH", "AH0", "M"])
        self.assertEqual(tr.heard_arpabet(word(["TH", "IY1", "M"], (1, "AH"))), ["TH", "AH1", "M"])

    def test_vowel_for_consonant_gets_primary_stress(self):
        self.assertEqual(tr.heard_arpabet(word(["T", "IY0"], (0, "AH"))), ["AH1", "IY0"])

    def test_deletion_and_distortion(self):
        self.assertEqual(tr.heard_arpabet(word(["G", "R", "EY0"], (1, "<DEL>"))), ["G", "EY0"])
        self.assertEqual(tr.heard_arpabet(word(["G", "R", "EY0"], (1, "R*"))), ["G", "R", "EY0"])

    def test_several_phones_for_one(self):
        self.assertEqual(tr.heard_arpabet(word(["S", "IH0", "T"], (1, "IH R"))), ["S", "IH0", "R", "T"])

    def test_unknown_or_inconsistent_is_none(self):
        self.assertIsNone(tr.heard_arpabet(word(["G", "R", "EY0"], (1, "<unk>"))))
        self.assertIsNone(tr.heard_arpabet(word(["G", "R"], (5, "S"))))
        bad = word(["G", "R"], (0, "S"))
        bad["mispronunciations"][0]["canonical-phone"] = "K"
        self.assertIsNone(tr.heard_arpabet(bad))


class TestTargets(unittest.TestCase):

    def test_target_ids_follow_heard_phones(self):
        ids = tr.target_ids([word(["DH", "AH0"]), word(["TH", "IY1", "M"], (0, "S"))], VOCAB)
        self.assertEqual([VOCAB[i] for i in ids], ["ð", "ə", "s", "iː", "m"])

    def test_unk_word_drops_the_utterance(self):
        self.assertIsNone(tr.target_ids([word(["DH", "AH0"]), word(["F", "AY1", "V"], (1, "<unk>"))], VOCAB))

    def test_phone_error_rate_normalizes(self):
        # length marks are dropped before comparing: "iː" and "i" are the same phone
        self.assertEqual(tr.phone_error_rate(["s", "i"], ["s", "iː"]), (0, 2))
        self.assertEqual(tr.phone_error_rate(["s"], ["s", "iː"]), (1, 2))


class TestF1(unittest.TestCase):

    def test_best_threshold_and_f1_at(self):
        wrong = np.array([True, True, False, False, False])
        scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
        threshold, f1 = tr.best_f1_threshold(wrong, scores)
        self.assertAlmostEqual(threshold, 0.8)
        self.assertAlmostEqual(f1, 1.0)
        self.assertAlmostEqual(tr.f1_at(wrong, scores, 0.7), 0.8)

    def test_speaker_split_holds_out_whole_speakers(self):
        class U:
            def __init__(self, speaker):
                self.speaker = speaker
        utts = [U(f"{s:04d}") for s in range(20) for _ in range(3)]
        train, val = tr.speaker_split(utts, val_share=0.1)
        self.assertEqual(len({u.speaker for u in val}), 2)
        self.assertFalse({u.speaker for u in train} & {u.speaker for u in val})


if __name__ == "__main__":
    unittest.main()
