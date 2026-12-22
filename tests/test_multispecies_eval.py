"""Tests for the multi-species evaluation helpers."""

from __future__ import annotations

import unittest

try:
    import numpy as np

    HAVE_NUMPY = True
except ModuleNotFoundError:  # pragma: no cover
    HAVE_NUMPY = False

from acis.evaluation.multispecies import stratified_folds


class StratifiedFoldTests(unittest.TestCase):
    def test_every_fold_sees_every_label(self) -> None:
        labels = ["a"] * 6 + ["b"] * 6 + ["c"] * 6
        folds = stratified_folds(labels, folds=3, seed=1)
        self.assertEqual(sum(len(fold) for fold in folds), len(labels))
        for fold in folds:
            self.assertEqual({labels[index] for index in fold}, {"a", "b", "c"})

    def test_folds_are_disjoint_and_cover_every_clip(self) -> None:
        labels = ["a", "b", "a", "b", "c", "c", "a", "b"]
        folds = stratified_folds(labels, folds=4, seed=3)
        seen: list[int] = []
        for fold in folds:
            seen.extend(fold)
        self.assertEqual(sorted(seen), list(range(len(labels))))
        self.assertEqual(len(seen), len(set(seen)))


@unittest.skipUnless(HAVE_NUMPY, "audio extra (numpy) is not installed")
class ClipSetTests(unittest.TestCase):
    def test_subset_keeps_labels_and_licences_aligned(self) -> None:
        from acis.evaluation.multispecies import ClipSet

        clipset = ClipSet(
            clip_ids=["a", "b", "c"],
            labels=["x", "y", "x"],
            licences=["CC-BY-4.0"] * 3,
            dsp=np.zeros((3, 2)),
            dsp_names=["f1", "f2"],
            embeddings=np.ones((3, 4)),
            audioset_scores=np.zeros((3, 5)),
        )
        subset = clipset.subset([2, 0])
        self.assertEqual(subset.labels, ["x", "x"])
        self.assertEqual(subset.clip_ids, ["c", "a"])
        self.assertEqual(subset.embeddings.shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
