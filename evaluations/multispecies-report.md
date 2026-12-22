# Multi-species baseline: giant otter function labels

Corpus: 441 unique recordings, 21 function labels, licence CC-BY-4.0.
Evaluation: 5 folds, group-disjoint (401 groups: duplicate clusters and pseudo-sessions), 2 augmented copies per training clip.

## What this is not

This is **not** a cross-species result. Only one species in the verified set carries
functional labels, so the cross-species question stays open and is reported as
blocked in the README. Folds hold out whole groups - near-duplicate clusters and consecutive-number pseudo-sessions - so no recording straddles a boundary. The session grouping is a heuristic from file numbering, documented in docs/multispecies-evaluation.md.

## Results

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| `majority_baseline` | 0.003 ± 0.001 | 0.034 | 0.050 | 0.000 | 0.034 |
| `dsp_only` | 0.485 ± 0.069 | 0.521 | 0.533 | 0.481 | 0.650 |
| `audioset_concepts` | 0.272 ± 0.039 | 0.320 | 0.314 | 0.472 | 0.366 |
| `yamnet_embedding` | 0.374 ± 0.064 | 0.411 | 0.430 | 0.320 | 0.485 |
| `fusion` | 0.434 ± 0.054 | 0.485 | 0.491 | 0.308 | 0.551 |

Shuffled-label control on the same split: YAMNet embedding macro-F1 0.054, measured features 0.040. That is what chance looks like here.

## Does the number survive a stricter split?

| Model | Clip-level folds | Group-disjoint folds | Group-disjoint + augmentation |
| --- | ---: | ---: | ---: |
| `majority_baseline` | 0.006 | 0.003 | 0.003 |
| `dsp_only` | 0.553 | 0.480 | 0.485 |
| `audioset_concepts` | 0.294 | 0.253 | 0.272 |
| `yamnet_embedding` | 0.364 | 0.328 | 0.374 |
| `fusion` | 0.428 | 0.376 | 0.434 |

## Per fold

| Fold | Train | Test | Majority label | DSP only | YAMNet embedding |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 352 | 89 | contact_call | 0.548 | 0.309 |
| 2 | 353 | 88 | contact_call | 0.468 | 0.309 |
| 3 | 353 | 88 | begging_scream_gradation | 0.582 | 0.401 |
| 4 | 353 | 88 | contact_call | 0.425 | 0.369 |
| 5 | 353 | 88 | begging_scream | 0.404 | 0.481 |

## Interpretation boundary

A prediction is an association between acoustics and a label someone else assigned
to a call. It is not a translation, and the labels are the authors' vocalization
types, not verified communicative function.
