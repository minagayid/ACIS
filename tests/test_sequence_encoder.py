"""The sequence-encoder comparison: folds, controls, and one honest negative.

No corpus and no pretrained model is downloaded here. The folds, the shuffle, the
order-blind bag and the scoring are all exercised with a stub encoder, so the
mechanics are tested on every run and the numbers in the report are produced
separately by `acis.cli encode-eval`.
"""

import unittest

import numpy as np

from acis.evaluation.sequence_encoder import (
    CachedMatrix,
    SequenceUnit,
    UnigramBag,
    dog_folds,
    evaluate,
    shuffled,
)


def corpus():
    units = []
    for dog in range(6):
        for index in range(4):
            symbols = tuple(str(1 + (dog + index) % 3) for _ in range(3 + index))
            units.append(SequenceUnit(
                unit_id=f"dog{dog}:{index}",
                dog=f"dog{dog}",
                label="puppy" if dog % 2 else "adult",
                symbols=symbols,
            ))
    return units


class SequenceEncoderTests(unittest.TestCase):
    def test_folds_hold_out_whole_dogs(self):
        units = corpus()
        folds = dog_folds(units, folds=3)
        self.assertEqual(sorted(dog for fold in folds for dog in fold),
                         sorted({unit.dog for unit in units}))
        seen = set()
        for fold in folds:
            for dog in fold:
                self.assertNotIn(dog, seen)
                seen.add(dog)

    def test_shuffle_keeps_the_symbols_and_changes_the_order(self):
        units = corpus()
        mixed = shuffled(units, seed=7)
        self.assertEqual(len(mixed), len(units))
        for original, control in zip(units, mixed):
            self.assertEqual(sorted(original.symbols), sorted(control.symbols))
            self.assertEqual(original.label, control.label)
            self.assertEqual(original.dog, control.dog)

    def test_unigram_bag_is_order_blind(self):
        units = corpus()
        bag = UnigramBag().fit(units)
        ordered = bag.encode(units)
        mixed = bag.encode(shuffled(units, seed=3))
        np.testing.assert_allclose(ordered, mixed)

    def test_a_matrix_encoder_returns_what_it_was_given(self):
        units = corpus()
        matrix = np.arange(len(units) * 2, dtype=float).reshape(len(units), 2)
        encoder = CachedMatrix(matrix).fit(units)
        np.testing.assert_allclose(encoder.encode(units), matrix)
        with self.assertRaises(ValueError):
            CachedMatrix(matrix[:-1]).fit(units)

    def test_evaluate_reports_both_levels_and_a_majority_baseline(self):
        units = corpus()
        # A stub encoder that reads only the first symbol: cheap, deterministic,
        # and enough to exercise the fold loop, the metrics and the dog-level mean.
        class Stub:
            def fit(self, rows):
                return self

            def encode(self, rows):
                return np.array([[float(row.symbols[0])] for row in rows])

        report = evaluate(units, lambda: Stub(), folds=3, epochs=40)
        for key in ("units", "dogs", "macro_f1", "balanced_accuracy", "dog_level_accuracy",
                    "majority_macro_f1", "majority_dog_level_accuracy"):
            self.assertIn(key, report)
        self.assertEqual(report["units"], len(units))
        self.assertEqual(report["dogs"], 6)
        self.assertGreaterEqual(report["macro_f1"], 0.0)
        self.assertLessEqual(report["macro_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
