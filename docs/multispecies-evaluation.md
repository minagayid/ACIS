# How the otter baseline is measured, and why the split changed

## The problem with the first number

The first otter run used clip-level stratified folds and reported macro-F1 0.553
for measured features. That number is real but flattering: the collection has no
session or individual metadata, so nothing stopped two takes of the same call
landing on opposite sides of a fold.

The published pipeline for this corpus, the Earth Species Project's own CNN
notebook, makes the point better than any argument: it trains on 85% of the clips,
then evaluates on `X_test = np.vstack((X_train, X_val))` and reports 100% accuracy.
That is a training-set score. It is the exact failure mode this repository exists
to avoid, and it is why every number here has a baseline and a control next to it.

## What the stricter split does

1. **Exact duplicates.** The collection ships every recording twice, once as
   `Audio S001_bark.wav` and once as `Audio_S001_bark.wav`, with identical bytes.
   The manifest hashes each file and keeps one: 882 files in, 441 unique clips.
2. **Near duplicates.** Clips cut from the same longer recording share spectral
   content but not bytes. Each clip is reduced to a mean-normalised log-mel
   profile, and pairs with cosine similarity >= 0.97 are merged into one group.
   On this corpus that yields 369 clusters for 441 clips, including a 40-clip
   cluster - the collection reuses stretches of the same recordings.
3. **Pseudo-sessions.** Recordings are numbered `S001` to `S441` in collection
   order. Consecutive numbers are grouped in blocks of ten as a session proxy.
   This is a heuristic and is documented as one: if the numbering does not follow
   recording sessions, the split is no stricter than random, never looser.
4. **Group-disjoint folds.** Groups (duplicate cluster and pseudo-session) are
   assigned whole to folds, so no group straddles a boundary.

## What it cost

| Model | Clip-level | Group-disjoint | Group-disjoint + augmentation |
| --- | ---: | ---: | ---: |
| majority baseline | 0.006 | 0.003 | 0.003 |
| measured features | 0.553 | 0.480 | 0.485 |
| AudioSet concepts | 0.294 | 0.253 | 0.272 |
| YAMNet embedding | 0.364 | 0.328 | 0.374 |
| fusion | 0.428 | 0.376 | 0.434 |
| shuffled-label control | 0.054 | 0.054 | 0.054 |

Macro-F1 over five folds. Augmentation is gain, timing shift, additive noise and
mild resampling applied to training clips only, two copies each, generated once per
corpus rather than once per fold.

## What the numbers say

- Measured spectral features are the strongest single representation on this
  corpus, and they lose the most when the split gets honest (-0.073). They are
  partly fitting recording conditions.
- The pretrained embedding and fusion gain the most from augmentation, and fusion
  ends up at 0.434 - above its own clip-level score. A model that needs
  augmentation to hold its number is a model that was leaning on recording
  identity.
- Nothing here is close to the shuffled control, so the task is real; nothing here
  is near the 100% a training-set evaluation would print, which is the point.

## Reproducing

```bash
python scripts/fetch_multispecies.py --output-dir data/multispecies
python -m acis.cli eval-multispecies \
  --manifest data/multispecies/manifest.jsonl --audio-root data/multispecies \
  --model data/models/yamnet/yamnet.tflite --labels data/models/yamnet/labels.txt \
  --group-disjoint --near-duplicates --augment-copies 2
```
