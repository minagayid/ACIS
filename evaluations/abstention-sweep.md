# What the abstention threshold buys

Corpus: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed. 4254 units from 25 dogs, 5 dog-disjoint folds, task `age_group`. Model: SoftmaxRegression over 26 measured features, one model per fold.

Every row is the same set of held-out probabilities, cut at a different threshold. Coverage is the share of held-out units the model answers; selective accuracy is how often those answers are right; the majority column is what a model that always said the commonest training label would score on exactly the same units.

| Threshold | Coverage | Answered | Selective accuracy | Majority at same coverage | Selective macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100.0% | 4254 | 17.7% | 16.5% | 0.177 |
| 0.05 | 100.0% | 4254 | 17.7% | 16.5% | 0.177 |
| 0.10 | 100.0% | 4254 | 17.7% | 16.5% | 0.177 |
| 0.15 | 100.0% | 4254 | 17.7% | 16.5% | 0.177 |
| 0.20 | 100.0% | 4254 | 17.7% | 16.5% | 0.177 |
| 0.25 | 97.7% | 4155 | 17.7% | 16.6% | 0.177 |
| 0.30 | 81.6% | 3470 | 17.3% | 16.5% | 0.174 |
| 0.35 | 58.8% | 2503 | 16.4% | 15.7% | 0.165 |
| 0.40 | 39.0% | 1658 | 15.4% | 15.0% | 0.156 |
| 0.45 | 25.6% | 1089 | 14.1% | 12.8% | 0.143 |
| 0.50 | 16.3% | 692 | 12.4% | 9.4% | 0.125 |
| 0.55 | 10.7% | 453 | 11.0% | 8.0% | 0.109 |
| 0.60 | 6.6% | 281 | 11.0% | 8.9% | 0.112 |
| 0.65 | 4.0% | 168 | 8.3% | 7.1% | 0.082 |
| 0.70 | 2.3% | 99 | 6.1% | 9.1% | 0.045 |
| 0.75 | 1.2% | 51 | 5.9% | 7.8% | 0.035 |
| 0.80 | 0.7% | 29 | 3.5% | 6.9% | 0.017 |
| 0.85 | 0.4% | 16 | 0.0% | 0.0% | 0.000 |
| 0.90 | 0.2% | 8 | 0.0% | 0.0% | 0.000 |
| 0.95 | 0.1% | 2 | 0.0% | 0.0% | 0.000 |

## Reading it

The best selective accuracy in the sweep is 17.7% at threshold 0.00, answering 100.0% of units (4254 of them).
At the CLI default of 0.60 the model answers 6.6% of units and is right 11.0% of the time, against 8.9% for the majority label on the same units.

A threshold is only worth tuning if confidence tracks correctness. Where the selective column sits at or below the majority column, the confidences are not carrying information about this task and the threshold is not the thing to fix - the features are.
