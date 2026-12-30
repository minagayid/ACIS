# ACIS real-audio evaluation

Dataset: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset (CC BY-NC-SA 4.0)
Task: predict `age_group` for a bark unit, with whole dogs held out.
Corpus: 4254 bark units from 25 dogs, 25 of them with audio on disk.
Audio: 16 kHz mono, measured with `acis.audio.dsp` (measured-audio-v1).
Pretrained representation: `yamnet-audioset-v1` (YAMNet, AudioSet, 1024-d).
Folds: 5 dog-disjoint folds, deterministic by hashed dog id.

## Interpretation boundary

These are predictive associations between acoustics and recorded metadata. They are not evidence of meaning, intent, emotion, or translation.

## Classification (4254 units, 5 labels)

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Brier | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | 0.054 ± 0.046 | 0.179 | 0.220 | 0.000 | 0.000 | 0.179 |
| `dsp_only` | 0.136 ± 0.038 | 0.177 | 0.160 | 0.895 | 0.947 | 0.194 |
| `audioset_concepts` | 0.129 ± 0.033 | 0.168 | 0.181 | 1.003 | 0.778 | 0.193 |
| `yamnet_embedding` | 0.151 ± 0.034 | 0.205 | 0.209 | 1.106 | 0.519 | 0.221 |
| `fusion` | 0.144 ± 0.034 | 0.197 | 0.168 | 1.148 | 0.471 | 0.222 |

Abstention uses a confidence threshold of 0.6; selective accuracy is accuracy on the clips the model did not abstain on.

## Per-fold macro-F1

| Fold | Held-out dogs | Train units | Test units | Majority label | DSP only | AudioSet concepts | YAMNet embedding | Fusion |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 5 | 3168 | 1086 | adolescent | 0.161862 | 0.099144 | 0.129394 | 0.122786 |
| 2 | 5 | 3062 | 1192 | adolescent | 0.19148 | 0.174681 | 0.199202 | 0.202099 |
| 3 | 5 | 4163 | 91 | adolescent | 0.098201 | 0.128968 | 0.15052 | 0.13533 |
| 4 | 5 | 3913 | 341 | adolescent | 0.139284 | 0.155081 | 0.174176 | 0.15426 |
| 5 | 5 | 2710 | 1544 | juvenile | 0.09122 | 0.087434 | 0.102781 | 0.103204 |

## Age regression (months, unseen dogs)

| Test units | MAE (months) | Mean-predictor MAE | Spearman |
| ---: | ---: | ---: | ---: |
| 1086 | 50.4 | 43.9 | -0.057 |
| 1192 | 45.1 | 40.5 | 0.014 |
| 91 | 54.4 | 42.8 | -0.024 |
| 341 | 69.9 | 69.8 | -0.056 |
| 1544 | 35.2 | 16.8 | -0.071 |

Mean over folds: MAE 51.0 months vs 42.7 for predicting the training mean; Spearman -0.039.

## Controls

Dog identity control (whole recordings held out, 25-way): top-1 0.262, top-5 0.689 against chance 0.040 / 0.200 over 25 dogs. This is the shortcut diagnostic: without it, a cross-dog result could be noise.

Longitudinal age tracking (train on a dog's earlier recordings, score its later ones): pooled Spearman 0.799, median per-dog Spearman -0.074, 9 of 20 dogs positive; pooled MAE 35.7 months.

## What would change the conclusion

- More dogs per age group, so a fold cannot lose an entire developmental stage.
- Session and device holdouts, not only dog holdouts.
- A second annotator for the age metadata and a documented collection protocol.
- A preregistered playback study before any functional claim.
