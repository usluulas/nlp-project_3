"""Check ROUGE on small examples with known overlaps."""
import unittest

from evaluation import score_summary


class EvaluationTests(unittest.TestCase):
    def test_reference_first(self):
        scores = score_summary("one two three four", "one two")
        self.assertAlmostEqual(scores["rouge1"].precision, 1)
        self.assertAlmostEqual(scores["rouge1"].recall, 0.5)
        self.assertAlmostEqual(scores["rouge1"].fmeasure, 2 / 3)
        self.assertAlmostEqual(scores["rouge2"].fmeasure, 0.5)

    def test_order_and_stemming(self):
        scores = score_summary("cats chase mice", "mice chase cat")
        self.assertAlmostEqual(scores["rouge1"].fmeasure, 1)
        self.assertAlmostEqual(scores["rouge2"].fmeasure, 0)
        self.assertAlmostEqual(scores["rougeL"].fmeasure, 1 / 3)

    def test_missing_text(self):
        for pair in [("", "text"), ("text", "  ")]:
            with self.assertRaises(ValueError):
                score_summary(*pair)
