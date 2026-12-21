import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
import nepali_labels as nl
import train_recognizer as tr

# A small recognizer vocabulary: blank first, as in the checkpoint.
VOCAB = ("<pad>", "<s>", "</s>", "<unk>", "v", "b", "w", "ɛ", "ɹ", "i", "ɡ", "ʊ", "d", "s", "ʃ", "eɪ")


def posteriors(tokens, peak=0.95, frames=4):
    """Log posteriors that say ``tokens`` in turn, ``frames`` frames each with a blank frame in between."""
    rows = []
    for token in tokens:
        for _ in range(frames):
            row = np.full(len(VOCAB), (1 - peak) / (len(VOCAB) - 1))
            row[VOCAB.index(token)] = peak
            rows.append(row)
        blank = np.full(len(VOCAB), (1 - peak) / (len(VOCAB) - 1))
        blank[0] = peak
        rows.append(blank)
    return np.log(np.array(rows, dtype=np.float32))


class TestWords(unittest.TestCase):

    def test_numbers_are_spelled_out(self):
        self.assertEqual(nl.spoken_words("27"), ["twenty", "seven"])
        self.assertEqual(nl.spoken_words("007"), ["zero", "zero", "seven"])
        self.assertEqual(nl.spoken_words("good"), ["good"])

    def test_dictionary_words_and_guesses(self):
        words, guessed = nl.canonical_words([{"word": "Very"}, {"word": "good,"}, {"word": "Sankarnagar."}])
        self.assertEqual([w for w, _ in words], ["VERY", "GOOD"])
        self.assertEqual(words[0][1], ("V", "EH1", "R", "IY0"))
        self.assertEqual(guessed, ["sankarnagar"])

    def test_variants(self):
        changes = nl.variants(("V", "EH1", "R", "IY0"))
        pairs = {(c["index"], c["pronounced-phone"]) for c in changes}
        self.assertIn((0, "B"), pairs)
        self.assertIn((0, "W"), pairs)
        self.assertIn((3, "IH"), pairs)
        self.assertTrue(all(c["canonical-phone"] == ("V", "EH", "R", "IY")[c["index"]] for c in changes))

    def test_final_deletion_only_after_a_consonant(self):
        self.assertIn("<DEL>", [c["pronounced-phone"] for c in nl.variants(("B", "EH1", "S", "T"))])
        self.assertNotIn("<DEL>", [c["pronounced-phone"] for c in nl.variants(("G", "UH1", "D"))])

    def test_variants_are_read_by_heard_arpabet(self):
        for change in nl.variants(("B", "EH1", "S", "T")):
            self.assertIsNotNone(tr.heard_arpabet({"phones": ["B", "EH1", "S", "T"], "mispronunciations": [change]}))


class TestLabelChunk(unittest.TestCase):

    def test_heard_substitution_is_written_as_a_mispronunciation(self):
        words = [("VERY", ("V", "EH1", "R", "IY0")), ("GOOD", ("G", "UH1", "D"))]
        lp = posteriors(["b", "ɛ", "ɹ", "i", "ɡ", "ʊ", "d"])
        entries, trials = nl.label_chunk(lp, VOCAB, words, margin=2.0)
        self.assertEqual(entries[0]["mispronunciations"],
                         [{"canonical-phone": "V", "index": 0, "pronounced-phone": "B"}])
        self.assertEqual(entries[1]["mispronunciations"], [])
        self.assertIn(("V", "B", True), trials)
        ids = tr.target_ids(entries, VOCAB)
        self.assertEqual([VOCAB[i] for i in ids], ["b", "ɛ", "ɹ", "i", "ɡ", "ʊ", "d"])

    def test_canonical_speech_keeps_the_dictionary_phones(self):
        words = [("VERY", ("V", "EH1", "R", "IY0")), ("GOOD", ("G", "UH1", "D"))]
        entries, _ = nl.label_chunk(posteriors(["v", "ɛ", "ɹ", "i", "ɡ", "ʊ", "d"]), VOCAB, words, margin=2.0)
        self.assertTrue(all(not e["mispronunciations"] for e in entries))
        self.assertTrue(all(e["phones-accuracy"] is None for e in entries))

    def test_too_few_frames_is_none(self):
        words = [("VERY", ("V", "EH1", "R", "IY0"))]
        self.assertIsNone(nl.label_chunk(posteriors(["v"], frames=1), VOCAB, words, margin=2.0))


class TestChunks(unittest.TestCase):

    @staticmethod
    def words(*spans):
        return [{"word": f"w{i}", "start": a, "end": b} for i, (a, b) in enumerate(spans)]

    def test_cut_at_the_widest_pause(self):
        ws = self.words((0, 1), (1.1, 2), (3.5, 4.5), (4.6, 5.5))
        runs = nl.chunk_words(ws, max_seconds=4, min_seconds=1)
        self.assertEqual([[w["word"] for w in r] for r in runs], [["w0", "w1"], ["w2", "w3"]])

    def test_short_run_joins_its_closest_neighbour(self):
        ws = self.words((0, 3), (3.2, 3.5), (5, 8))
        runs = nl.chunk_words(ws, max_seconds=4, min_seconds=1)
        self.assertEqual([[w["word"] for w in r] for r in runs], [["w0", "w1"], ["w2"]])

    def test_bounds_stop_halfway_to_the_neighbours(self):
        ws = self.words((1, 2), (2.1, 3))
        self.assertEqual(nl.chunk_bounds(ws[1:], ws[0], None, 0, 10), (2.05, 3 + nl.PAD_SECONDS))

    def test_folder_names(self):
        self.assertEqual(nl.parse_folder("band-6-5--L53oCpakJ4"), (6.5, "-L53oCpakJ4"))
        self.assertIsNone(nl.parse_folder("question_set.json"))


class TestExtraRowsInTraining(unittest.TestCase):

    def test_machine_labelled_rows_have_no_mdd_scores(self):
        class U:
            text = "VERY GOOD"
            words = [{"text": "VERY", "phones": ["V", "EH1", "R", "IY0"], "phones-accuracy": None}]
        self.assertEqual(tr.mdd_scores(np.zeros((10, len(VOCAB))), U(), VOCAB), ([], []))


if __name__ == "__main__":
    unittest.main()
