# ACIS real-audio evaluation

Dataset: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset (CC BY-NC-SA 4.0)
Task: predict `age_group` for a bark unit, with whole dogs held out.
Corpus: 13431 bark units from 50 dogs, 50 of them with audio on disk.
Audio: 16 kHz mono, measured with `acis.audio.dsp` (measured-audio-v1).
Pretrained representation: `yamnet-audioset-v1` (YAMNet, AudioSet, 1024-d).
Folds: 5 dog-disjoint folds, deterministic by hashed dog id.

## Interpretation boundary

These are predictive associations between acoustics and recorded metadata. They are not evidence of meaning, intent, emotion, or translation.

## Classification (13431 units, 5 labels)

| Model | Macro-F1 (mean ± sd) | Accuracy | Balanced accuracy | Brier | Abstention | Selective accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | 0.102 ± 0.051 | 0.382 | 0.200 | 0.000 | 0.000 | 0.382 |
| `dsp_only` | 0.154 ± 0.031 | 0.183 | 0.185 | 0.872 | 0.969 | 0.189 |
| `audioset_concepts` | 0.146 ± 0.023 | 0.179 | 0.183 | 0.906 | 0.885 | 0.208 |
| `yamnet_embedding` | 0.159 ± 0.022 | 0.194 | 0.193 | 0.950 | 0.820 | 0.197 |
| `fusion` | 0.158 ± 0.025 | 0.188 | 0.239 | 0.991 | 0.745 | 0.186 |

Abstention uses a confidence threshold of 0.6; selective accuracy is accuracy on the clips the model did not abstain on.

## Per-fold macro-F1

| Fold | Held-out dogs | Train units | Test units | Majority label | DSP only | AudioSet concepts | YAMNet embedding | Fusion |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 10 | 10319 | 3112 | adolescent | 0.166705 | 0.175056 | 0.187657 | 0.195131 |
| 2 | 10 | 10445 | 2986 | adolescent | 0.185493 | 0.14848 | 0.154718 | 0.160345 |
| 3 | 10 | 10006 | 3425 | adolescent | 0.108703 | 0.107764 | 0.149318 | 0.135948 |
| 4 | 10 | 10775 | 2656 | adolescent | 0.182154 | 0.15945 | 0.177161 | 0.171571 |
| 5 | 10 | 12179 | 1252 | adolescent | 0.12821 | 0.139726 | 0.126286 | 0.126403 |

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
