"""The transformer language model: coverage, causality, and a control that moves."""

from __future__ import annotations

import unittest

from acis.nlp.ngram import NGramLanguageModel
from acis.nlp.transcripts import shuffled

try:  # torch is the optional ``lm`` extra
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_TORCH = False

if HAVE_TORCH:
    from acis.nlp.transformer import TransformerLanguageModel


def structured_corpus(count: int = 240, seed: int = 7) -> list[list[str]]:
    """Sequences that only a model with context can predict.

    Every sequence walks a small cycle, so the next symbol is decided by the
    previous one. A unigram model sees a flat distribution; anything that reads
    context should beat it by a wide margin.
    """

    import random

    rng = random.Random(seed)
    cycle = ["1", "2", "3", "4", "5"]
    sequences = []
    for _ in range(count):
        start = rng.randrange(len(cycle))
        length = rng.randrange(6, 18)
        sequences.append([cycle[(start + step) % len(cycle)] for step in range(length)])
    return sequences


@unittest.skipUnless(HAVE_TORCH, "the transformer needs the lm extra (torch)")
class TransformerLanguageModelTest(unittest.TestCase):
    def build(self, **overrides):
        options = {"context": 8, "embedding_dim": 16, "layers": 1, "heads": 2, "epochs": 6, "batch_size": 32}
        options.update(overrides)
        return TransformerLanguageModel(**options)

    def test_windows_score_every_token_exactly_once(self):
        model = self.build()
        sequences = [["1", "2", "3"], ["4"], ["5", "5", "5", "5"]]
        model.fit(sequences)
        _, tokens = model._nll(sequences)
        self.assertEqual(tokens, sum(len(sequence) + 1 for sequence in sequences))

    def test_long_sequence_is_cut_into_blocks_without_gaps(self):
        model = self.build(context=4)
        sequence = ["1", "2", "3", "4", "5", "1", "2", "3", "4"]
        model.fit([sequence])
        windows = model._windows(model._ids(sequence))
        covered = sum(len(targets) for _, targets in windows)
        self.assertEqual(covered, len(sequence) + 1)
        self.assertTrue(all(len(inputs) <= 4 for inputs, _ in windows))

    def test_scoring_is_causal(self):
        """Appending tokens must not change the score of the tokens before them."""

        model = self.build()
        model.fit(structured_corpus())
        prefix = ["1", "2", "3", "4"]
        longer = prefix + ["5", "1", "2"]
        # The prefix scores len(prefix) + 1 tokens because it ends with EOS; the
        # tokens that matter here are the ones before it.
        self.assertEqual(
            [round(value, 6) for value in model.log_probabilities(prefix)[: len(prefix)]],
            [round(value, 6) for value in model.log_probabilities(longer)[: len(prefix)]],
        )

    def test_learning_beats_the_unigram_and_loses_it_when_order_is_shuffled(self):
        corpus = structured_corpus()
        train, test = corpus[:200], corpus[200:]
        model = self.build().fit(train)
        unigram = NGramLanguageModel(order=1).fit(train)
        ordered = model.perplexity(test)
        shuffled_perplexity = model.perplexity([shuffled(sequence, seed=1) for sequence in test])
        self.assertLess(ordered, unigram.perplexity(test))
        self.assertLess(ordered, shuffled_perplexity)

    def test_vocabulary_carries_bos_and_eos_and_ignores_unknown_symbols(self):
        model = self.build().fit([["1", "2"], ["2", "3"]])
        self.assertIn("1", model._stoi)
        self.assertNotIn("99", model._stoi)
        self.assertEqual(model._ids(["99", "1"])[1], model._stoi["1"])


if __name__ == "__main__":
    unittest.main()
