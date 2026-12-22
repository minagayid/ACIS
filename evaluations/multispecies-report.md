# Multi-species baseline: giant otter function labels

Corpus: 441 unique recordings, 21 function labels, licence CC-BY-4.0.
Evaluation: 5 stratified folds over clips.

## What this is not

This is **not** a cross-species result. Only one species in the verified set carries
functional labels, so the cross-species question stays open and is reported as
blocked in the README. The otter collection also has no session or individual key,
so folds cannot hold out a caller or a recording session: clip-level folds overstate
generalisation and the numbers below should be read with that in mind.

## Results

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| `majority_baseline` | 0.006 ± 0.000 | 0.068 | 0.048 | 0.000 | 0.068 |
| `dsp_only` | 0.553 ± 0.054 | 0.562 | 0.567 | 0.447 | 0.672 |
| `audioset_concepts` | 0.294 ± 0.034 | 0.324 | 0.312 | 0.379 | 0.381 |
| `yamnet_embedding` | 0.364 ± 0.051 | 0.404 | 0.395 | 0.311 | 0.454 |
| `fusion` | 0.428 ± 0.046 | 0.474 | 0.460 | 0.274 | 0.520 |

Shuffled-label control on the same split: YAMNet embedding macro-F1 0.054, measured features 0.040. That is what chance looks like here.

## Per fold

| Fold | Train | Test | Majority label | DSP only | YAMNet embedding |
| ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 352 | 89 | snort | 0.621 | 0.382 |
| 2 | 353 | 88 | begging_scream | 0.468 | 0.341 |
| 3 | 353 | 88 | contact_call | 0.574 | 0.303 |
| 4 | 353 | 88 | snort | 0.514 | 0.342 |
| 5 | 353 | 88 | snort | 0.585 | 0.454 |

## Interpretation boundary

A prediction is an association between acoustics and a label someone else assigned
to a call. It is not a translation, and the labels are the authors' vocalization
types, not verified communicative function.
