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
| Interpolated unigram + bigram + trigram (weights fit on training dogs) | 2.900 |
| Neural MLP | 2.986 |
| 5-gram | 2.809 |
| Transformer (2 layers, 128-d, context 64, 3 epochs per fold) | 2.613 |

## Order-shuffled controls

The same models, scored on held-out sequences whose token order has been permuted. A model that scores the same on shuffled input is learning which symbols occur, not in what order.

| Model | Held-out perplexity |
| --- | ---: |
| 3-gram, order shuffled | 7.182 |
| Neural MLP, order shuffled | 7.211 |
| 5-gram, order shuffled | 6.671 |
| Transformer, order shuffled | 5.446 |

## Bootstrap over dogs

Perplexity with a 95% interval from resampling the held-out dogs of the last fold (50 animals), so the interval reflects how few animals there are rather than how many tokens. The models in this table are refitted once on the training dogs of that fold; the other four folds are not in this interval.

| Model | Mean | 95% interval |
| --- | ---: | --- |
| unigram | 12.77 | 11.19 - 14.57 |
| ngram | 2.90 | 2.62 - 3.22 |
| interpolated | 3.44 | 3.21 - 3.74 |
| long ngram | 2.83 | 2.53 - 3.21 |
| transformer | 2.59 | 2.33 - 2.88 |

## The transformer

The transformer is a decoder-only model trained from scratch on the training dogs of each fold: 2 layers, 128-d, 4 attention heads, context of 64 tokens, 3 epochs, learned positions, tied output projection, no dropout. It is the same token stream as the n-gram rows - a sequence is `[BOS] + tokens + [EOS]` and the BOS is context only - and a sequence longer than the context is cut into non-overlapping blocks, so every token is predicted exactly once. Perplexity is therefore the same quantity for every row in the table, which is the only way the comparison means anything.

Its shuffled control is the same model fitted on the same training dogs and scored on held-out sequences whose order has been permuted token by token. If the transformer only learnt which symbols occur, the two columns would meet.

Against the strongest count-based model it is 7.0% lower on average (2.613 against 2.809), and it wins in 5 of 5 folds. The dog-level bootstrap intervals of the two models overlap because they are built from the same few animals, so the per-fold ordering and the paired interval over dogs below are the stronger half of that evidence.

## Paired difference over dogs

Paired over dogs, produced by `scripts/lm_paired.py`: both models refitted per fold on the same training dogs, each of the 50 held-out dogs across 5 folds scored separately, then 400 resamples of whole dogs within each fold and the five fold perplexities averaged. The 5-gram scores 2.810 and the transformer 2.601, a difference of 0.209 with a 95% interval of 0.179 to 0.242; 400 of 400 resamples favour the transformer. This is the interval the per-model table cannot give, and it does not include zero.

## Identity from sequence shape

Closed-set identification: every dog keeps a language model of its own sequences, each dog's sequences are split into folds, and a held-out sequence is assigned to the dog whose model finds it most likely.

Mean over folds: bigram 0.310, unigram 0.206, chance 0.020 over 50 dogs.

## Per fold

| Fold | Train units | Test units | Unigram | 3-gram | Neural | 5-gram | Transformer | Transformer (shuffled) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10319 | 3112 | 14.41 | 2.96 | 3.10 | 2.88 | 2.67 | 5.85 |
| 2 | 10445 | 2986 | 12.98 | 2.81 | 2.95 | 2.70 | 2.52 | 4.39 |
| 3 | 10006 | 3425 | 13.39 | 2.88 | 2.94 | 2.86 | 2.65 | 6.06 |
| 4 | 10775 | 2656 | 13.06 | 2.87 | 2.96 | 2.80 | 2.62 | 5.55 |
| 5 | 12179 | 1252 | 12.81 | 2.90 | 2.98 | 2.82 | 2.60 | 5.37 |

## Reading the numbers

A contextual model that beats the unigram model on real sequences and loses
that edge once the order is shuffled is evidence of sequential structure that
generalises across dogs. A model that does equally well on shuffled input is
only learning token frequencies.
