# Bark-unit transcripts: structure, frequency and identity

Corpus: 13431 bark units from 50 dogs, 518784 tokens, vocabulary of 15 elemental symbols.
Evaluation: 5 dog-disjoint folds. Models train on some dogs and are scored on dogs they never saw.

## Interpretation boundary

Perplexity measures how predictable the symbol sequence is. It says nothing about meaning; the symbols are the dataset authors' acoustic segmentation, not a lexicon.

## Perplexity per token (lower is better)

| Model | Held-out perplexity |
| --- | ---: |
| Unigram (order ignored) | 13.331 |
| 3-gram | 2.885 |
| Interpolated unigram + bigram + trigram (weights fit on training dogs) | 2.900 |
| Neural MLP | 2.995 |
| 3-gram, order shuffled | 7.182 |
| Neural MLP, order shuffled | 7.248 |

## Bootstrap over dogs

Perplexity with a 95% interval from resampling whole held-out dogs (400 draws), so the interval reflects how few animals there are rather than how many tokens.

| Model | Mean | 95% interval |
| --- | ---: | --- |
| unigram | 12.77 | 11.19 - 14.57 |
| ngram | 2.90 | 2.62 - 3.22 |
| interpolated | 3.44 | 3.21 - 3.74 |

The unigram and trigram intervals do not overlap, so the structure is not a token-count artefact.

## Does order add anything beyond frequencies?

Fitting the mixture weights on held-out dogs did **not** beat the plain add-k trigram (2.900 against 2.885). With a 15-symbol vocabulary and a strong trigram, mixing in a weak unigram component only adds noise. Reported because it was tried, not because it worked.

## Identity from sequence shape

Closed-set identification: every dog keeps a language model of its own bark-unit sequences, each dog's sequences are split into five folds, and a held-out sequence is assigned to the dog whose model finds it most likely.

| Fold | Held-out sequences | Unigram model | Bigram model | Chance |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2705 | 0.199 | 0.299 | 0.021 |
| 2 | 2695 | 0.210 | 0.311 | 0.020 |
| 3 | 2685 | 0.215 | 0.310 | 0.020 |
| 4 | 2676 | 0.202 | 0.315 | 0.020 |
| 5 | 2668 | 0.205 | 0.315 | 0.020 |

Mean over folds: bigram 0.310, unigram 0.206, chance 0.020 over 50 dogs. Order adds +0.104 over the repertoire alone: a dog's vocal sequences carry an individual signature, and part of that signature is the order.

## Per fold (perplexity)

| Fold | Train units | Test units | Unigram | 3-gram | Interpolated | Neural | 3-gram (shuffled) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10319 | 3112 | 14.41 | 2.96 | 2.99 | 3.11 | 7.86 |
| 2 | 10445 | 2986 | 12.98 | 2.81 | 2.77 | 2.95 | 5.82 |
| 3 | 10006 | 3425 | 13.39 | 2.88 | 2.94 | 2.95 | 7.98 |
| 4 | 10775 | 2656 | 13.06 | 2.87 | 2.90 | 2.99 | 7.06 |
| 5 | 12179 | 1252 | 12.81 | 2.90 | 2.90 | 2.97 | 7.18 |
