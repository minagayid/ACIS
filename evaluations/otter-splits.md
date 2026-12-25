# Giant otter function baseline: three split rules

**Most of the published number was session proximity.** Measured features score macro-F1 0.553 with clips split at random, 0.532 with recordings held out, and 0.193 with runs of ten consecutively numbered recordings held out - 35% of the clip-level figure survives the strictest split, still far above the 0.004 majority baseline.

Corpus: giant otter, Mumm & Knornschild (2016), CC BY 4.0, fetched not committed. 441 unique clips in 441 recordings, 21 vocalisation types, measured features only (no TFLite runtime present). 441 duplicate files were dropped by SHA-256 before scoring: the collection ships every recording twice under two filenames, and counting both would have leaked the same bytes into train and test.

| Split | Macro-F1 | Accuracy | Balanced accuracy | Abstention |
| --- | ---: | ---: | ---: | ---: |
| clip-level (random) | 0.553 | 0.562 | 0.567 | 0.447 |
| recording-grouped | 0.532 | 0.569 | 0.584 | 0.456 |
| ten-recording blocks (strictest available) | 0.193 | 0.383 | 0.390 | 0.438 |
| majority baseline (same folds as grouped) | 0.004 | 0.048 | 0.049 | - |

## What the split actually does here

The concern that prompted this run was several clips per recording, which would let a clip-level split train and test on the same animal's same session. It does not apply to this collection: each recording holds one clip, and the 882 files fetched collapse to 441 by hash. So recording-grouping cannot be stricter than clip-level here, and the two rows differ only by fold composition. The block row is the honest test of the same worry - it holds out runs of ten consecutively numbered recordings, which is the closest thing to a session key the collection supports.

What this does not settle: whether these features transfer between species. One species with a verified licence is a baseline, and the multi-species report's own position - that nothing here shows transfer - is unchanged by a better split within one species.
