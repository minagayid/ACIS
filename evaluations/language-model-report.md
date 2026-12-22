# Bark-unit transcript language models

Corpus: 13431 bark units, 518784 tokens, vocabulary of 15 elemental symbols.
Mean sequence length 38.626 tokens (median 24.0); 219 distinct bigrams, 2164 distinct trigrams.
Evaluation: 5 dog-disjoint folds; models are trained on some dogs and scored on dogs they never saw.

## Interpretation boundary

Perplexity measures how predictable the symbol sequence is. It says nothing about meaning, and the symbols are the dataset authors' acoustic segmentation, not a lexicon.

## Perplexity per token (lower is better)

| Model | Held-out perplexity |
| --- | ---: |
| Unigram (order ignored) | 13.331 |
| 3-gram | 2.885 |
| Neural MLP | 2.967 |
| 3-gram, order shuffled | 7.182 |
| Neural MLP, order shuffled | 7.186 |

## Per fold

| Fold | Train units | Test units | Unigram | 3-gram | Neural | 3-gram (shuffled) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10319 | 3112 | 14.41 | 2.96 | 3.07 | 7.86 |
| 2 | 10445 | 2986 | 12.98 | 2.81 | 2.86 | 5.82 |
| 3 | 10006 | 3425 | 13.39 | 2.88 | 2.95 | 7.98 |
| 4 | 10775 | 2656 | 13.06 | 2.87 | 2.97 | 7.06 |
| 5 | 12179 | 1252 | 12.81 | 2.90 | 2.99 | 7.18 |

## Reading the numbers

A contextual model that beats the unigram model on real sequences and loses
that edge once the order is shuffled is evidence of sequential structure that
generalises across dogs. A model that does equally well on shuffled input is
only learning token frequencies.
