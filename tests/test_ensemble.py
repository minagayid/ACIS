"""Tests for the interpolated language model and the identification helper."""

from __future__ import annotations

import unittest

try:
    import numpy as np

    HAVE_NUMPY = True
except ModuleNotFoundError:  # pragma: no cover
    HAVE_NUMPY = False


@unittest.skipUnless(HAVE_NUMPY, "audio extra (numpy) is not installed")
class InterpolatedModelTests(unittest.TestCase):
    def test_weights_are_a_distribution(self) -> None:
        from acis.nlp.ensemble import InterpolatedLanguageModel

        train = [["1", "1", "3", "3"], ["2", "9", "2", "9"], ["1", "3", "2", "9"]]
        model = InterpolatedLanguageModel().fit(train, train)
        self.assertAlmostEqual(sum(model.weights), 1.0, places=6)
        self.assertEqual(len(model.weights), 3)
        self.assertTrue(all(weight >= 0 for weight in model.weights))

    def test_interpolation_beats_unigram_on_structured_data(self) -> None:
        from acis.nlp.ensemble import InterpolatedLanguageModel
        from acis.nlp.ngram import NGramLanguageModel

        train = [["1", "1", "1", "3"], ["1", "1", "1", "3"], ["2", "2", "9"], ["2", "2", "9"]] * 3
        held = [["1", "1", "1", "3"], ["2", "2", "9"]]
        unigram = NGramLanguageModel(order=1).fit(train)
        model = InterpolatedLanguageModel().fit(train, train)
        self.assertLess(model.perplexity(held), unigram.perplexity(held))


@unittest.skipUnless(HAVE_NUMPY, "audio extra (numpy) is not installed")
class IdentificationTests(unittest.TestCase):
    def test_identify_group_prefers_the_matching_model(self) -> None:
        from acis.nlp.ensemble import identify_group
        from acis.nlp.ngram import NGramLanguageModel

        left = [["1", "1", "3"]] * 5
        right = [["2", "9", "2"]] * 5
        models = {"a": NGramLanguageModel(order=2).fit(left), "b": NGramLanguageModel(order=2).fit(right)}
        result = identify_group(models, {"a": [["1", "1", "3"]], "b": [["2", "9", "2"]]})
        self.assertEqual(result["sequences"], 2)
        self.assertAlmostEqual(result["top1_accuracy"], 1.0)

    def test_bootstrap_returns_intervals(self) -> None:
        from acis.nlp.ensemble import bootstrap_perplexity
        from acis.nlp.ngram import NGramLanguageModel

        groups = {f"d{i}": [["1", "3", "3"]] for i in range(4)}
        models = {"unigram": NGramLanguageModel(order=1).fit([["1", "3", "3"]] * 4)}
        summary = bootstrap_perplexity(models, groups, resamples=20)
        self.assertIn("unigram", summary)
        self.assertLessEqual(summary["unigram"]["low"], summary["unigram"]["high"])


if __name__ == "__main__":
    unittest.main()
