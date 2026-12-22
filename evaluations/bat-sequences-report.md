# Egyptian fruit bat: call sequences as language

Corpus: 244 clips from 9 emitters, licence CC-BY-ND-4.0.
Segmentation: adaptive energy threshold; 6.57 syllables per call on average (median 5.0), 32 calls with a single syllable.
Symbols: 8 syllable clusters, 8 observed in this subset.
Folds: 5, stratified by emitter; every fold holds out whole clips, not emitters.

## Interpretation boundary

Nothing here claims the syllables are words or that the calls carry meaning. It asks whether the
sequence of syllables is more predictable, and more informative, than the set of syllables alone.

## Language model over syllable sequences

| Model | Held-out perplexity |
| --- | ---: |
| unigram (order ignored) | 6.827 |
| 2-gram | 4.691 |
| 2-gram, order shuffled | 5.653 |

## Emitter prediction: does order add anything?

| Features | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| majority baseline | - | 0.164 |
| syllable counts (bag) | 0.387 | 0.459 |
| syllable counts + bigrams (order) | 0.320 | 0.381 |

Order adds -0.067 macro-F1 over the bag of syllables.

## Does order survive regularisation?

| Feature set | Bag macro-F1 | Order macro-F1 | Order gain |
| --- | ---: | ---: | ---: |
| default | 0.392 | 0.281 | -0.111 |
| bigrams>=5, l2 1e-2 | 0.387 | 0.320 | -0.067 |
| bigrams>=10, l2 1e-1 | 0.363 | 0.346 | -0.017 |

The gap narrows as rare bigrams are dropped and regularisation increases, but the bag of syllables stays ahead in every setting. On 244 clips the honest reading is that syllable order does not add identity information beyond syllable frequency.

## What this corpus cannot show

- Ten emitters from one colony: a result here is about these bats, not bats.
- No context or behaviour labels in this release (the 10k subset carries emitter only),
  so this cannot test whether a sequence predicts what the caller was doing.
- Segmentation is a threshold on energy, not a phonetic segmentation: a different
  threshold would change the symbol strings, and the numbers should be read as
  sensitive to that choice.
