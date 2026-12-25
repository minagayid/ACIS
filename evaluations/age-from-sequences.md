# Age group from bark-sequence statistics, dog-disjoint

**No reliable gain over the baseline.** Five dog-disjoint folds give 0.400 against 0.280 for the majority label on 25 dogs, a difference of +0.120 whose 95% interval (-0.120 to +0.360) includes zero, with a permutation p of 0.104, and leave-one-dog-out turns it negative (0.320 against 0.400).

Corpus: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed. 25 dogs, 4254 bark units, 38 per-dog sequence statistics. Split: 5 dog-disjoint folds, so no animal is scored by a model that saw it.

## The numbers

| Measure | Value |
| --- | ---: |
| dog-level accuracy (5-fold, dog-disjoint) | 0.400 |
| majority baseline, same folds | 0.280 |
| difference | +0.120 |
| 95% interval on that difference, resampling dogs | -0.120 to +0.360 |
| permutation test (1200 shuffles of the labels across dogs) | p = 0.104 |
| leave-one-dog-out accuracy | 0.320 (baseline 0.400, 25 dogs) |

## What the sample can and cannot support

There are 10 adolescent, 7 adult, 5 senior, 2 juvenile, 1 puppy dogs. Two classes hold three animals between them, so a fold can train without ever seeing a juvenile or a puppy, and no model can be asked to predict a class it never saw. That is a limit of the corpus, not of the method, and it caps what any dog-level result here can mean.

The interval is wide for the same reason: it resamples the dogs that were scored, and there are only a couple of dozen of them. A p value from this sample can be clean while the effect is still too small to use, which is why the effect size and the interval are above it rather than behind it.

## Reading it

Sequence structure was the strongest signal in this corpus on the language-model task, but it does not carry age group across animals either. With the earlier negative on per-bark acoustics, the honest summary is that age is not recoverable across dogs from bark audio with the representations tested here, at this sample size.
