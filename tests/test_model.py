import unittest
from hmm_tagger.model import HMMPOSTagger


CORPUS = [
    [("the", "DET"), ("cat", "NOUN"), ("runs", "VERB")],
    [("a", "DET"), ("dog", "NOUN"), ("eats", "VERB"), ("food", "NOUN")],
]


class HMMTaggerTests(unittest.TestCase):
    def setUp(self):
        self.model = HMMPOSTagger().fit(CORPUS)

    def test_predicts_known_sentence(self):
        self.assertEqual(self.model.predict(["the", "cat", "runs"]), ["DET", "NOUN", "VERB"])

    def test_unknown_word_is_smoothed(self):
        tags = self.model.predict(["the", "bird"])
        self.assertEqual(len(tags), 2)
        self.assertEqual(tags[0], "DET")

    def test_training_accuracy(self):
        self.assertGreaterEqual(self.model.accuracy(CORPUS), 0.75)

    def test_requires_fit(self):
        with self.assertRaises(RuntimeError):
            HMMPOSTagger().predict(["word"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            HMMPOSTagger(smoothing=0)
        with self.assertRaises(ValueError):
            self.model.predict([])


if __name__ == "__main__":
    unittest.main()
