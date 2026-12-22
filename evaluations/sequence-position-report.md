# ACIS real-audio evaluation

Dataset: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset (CC BY-NC-SA 4.0)
Task: predict `sequence_position` for a bark unit, with whole dogs held out.
Corpus: 13431 bark units from 50 dogs, 50 of them with audio on disk.
Audio: 16 kHz mono, measured with `acis.audio.dsp` (measured-audio-v1).
Pretrained representation: `yamnet-audioset-v1` (YAMNet, AudioSet, 1024-d).
Folds: 5 dog-disjoint folds, deterministic by hashed dog id.

## Interpretation boundary

These are predictive associations between acoustics and recorded metadata. They are not evidence of meaning, intent, emotion, or translation.

## Classification (13431 units, 3 labels)

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Brier | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | 0.279 ± 0.006 | 0.721 | 0.333 | 0.000 | 0.000 | 0.721 |
| `dsp_only` | 0.322 ± 0.024 | 0.408 | 0.381 | 0.651 | 0.980 | 0.752 |
| `audioset_concepts` | 0.303 ± 0.015 | 0.389 | 0.346 | 0.703 | 0.850 | 0.426 |
| `yamnet_embedding` | 0.308 ± 0.016 | 0.375 | 0.361 | 0.695 | 0.773 | 0.461 |
| `fusion` | 0.324 ± 0.011 | 0.404 | 0.374 | 0.687 | 0.749 | 0.476 |

Abstention uses a confidence threshold of 0.6; selective accuracy is accuracy on the clips the model did not abstain on.

## Per-fold macro-F1

| Fold | Held-out dogs | Train units | Test units | Majority label | DSP only | AudioSet concepts | YAMNet embedding | Fusion |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 10 | 10319 | 3112 | start | 0.317661 | 0.322156 | 0.333012 | 0.337466 |
| 2 | 10 | 10445 | 2986 | start | 0.31847 | 0.292819 | 0.306903 | 0.317522 |
| 3 | 10 | 10006 | 3425 | start | 0.355892 | 0.306819 | 0.314863 | 0.335747 |
| 4 | 10 | 10775 | 2656 | start | 0.283534 | 0.313807 | 0.292899 | 0.310069 |
| 5 | 10 | 12179 | 1252 | start | 0.332399 | 0.281609 | 0.289955 | 0.320007 |

## Age regression (months, unseen dogs)

| Test units | MAE (months) | Mean-predictor MAE | Spearman |
| ---: | ---: | ---: | ---: |
| 3112 | 43.6 | 40.1 | -0.015 |
| 2986 | 74.1 | 73.9 | 0.024 |
| 3425 | 33.0 | 24.5 | -0.007 |
| 2656 | 45.3 | 46.5 | -0.002 |
| 1252 | 33.7 | 26.9 | 0.000 |

Mean over folds: MAE 46.0 months vs 42.4 for predicting the training mean; Spearman -0.000.

## Controls

Dog identity control (whole bark sequences held out, 50-way): top-1 0.221, top-5 0.566 against chance 0.020 / 0.100 over 50 dogs. This is the shortcut diagnostic: without it, a cross-dog result could be noise.

Longitudinal age tracking (train on a dog's earlier recordings, score its later ones): pooled Spearman 0.886, median per-dog Spearman -0.053, 17 of 39 dogs positive; pooled MAE 21.1 months.

## What would change the conclusion

- More dogs per age group, so a fold cannot lose an entire developmental stage.
- Session and device holdouts, not only dog holdouts.
- A second annotator for the age metadata and a documented collection protocol.
- A preregistered playback study before any functional claim.
