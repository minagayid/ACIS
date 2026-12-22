# Real-audio pipeline

The original scaffold read acoustic summaries out of the annotation JSONL. It
never opened a WAV file, so every number it reported came from hand-written
fixtures. This document describes the pipeline that replaced that gap, and the
numbers it produced on a public corpus of real dog vocalizations.

## What runs

```
WAV file
  -> acis.audio.wav        decode PCM to mono float32 at 16 kHz
  -> acis.audio.dsp        measure 26 acoustic features (canonical six + shape, pitch, bands)
  -> acis.audio.embedding  YAMNet (AudioSet, 16 MB, Apache-2.0) -> 1024-d embedding + 521 concept scores
  -> acis.features         append-only feature store (features.jsonl + embeddings.bin)
  -> acis.models.linear    balanced softmax regression / ridge regression
  -> acis.evaluation       dog-disjoint cross-validation, dog-level aggregation, abstention
```

Nothing in the path needs a GPU, a paid API, or a network connection at
inference time. `numpy` and a TFLite runtime are optional extras
(`pip install -e ".[audio,embedding]"`); without them the standard-library
contracts and tests still run.

## Corpus

`ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset` (CC BY-NC-SA 4.0):
79,142 bark units from 125 dogs across six breeds, with breed, age in months,
developmental age group and a symbolic elemental bark-unit transcript per clip.
The run recorded here used the 50 dogs in shards 76-125: **13,431 bark units,
all measured and embedded with zero failures** (about 3.5 minutes on one CPU
core, 110 clips/second).

```bash
python scripts/fetch_models.py
python scripts/fetch_canine.py --dogs 76-125
python -m acis.cli extract --build-manifest \
  --metadata data/canine/metadata.tsv --manifest data/canine/manifest.jsonl \
  --dog-range 76 125 --audio-root data/canine/audio --features-dir data/canine/features \
  --model data/models/yamnet/yamnet.tflite --labels data/models/yamnet/labels.txt
python -m acis.cli eval-canine --manifest data/canine/manifest.jsonl \
  --features-dir data/canine/features
python -m acis.cli lm --manifest data/canine/manifest.jsonl
```

## Results

Full tables: [`evaluations/real-report.md`](../evaluations/real-report.md),
[`evaluations/sequence-position-report.md`](../evaluations/sequence-position-report.md) and
[`evaluations/language-model-report.md`](../evaluations/language-model-report.md).
Raw numbers: [`evaluations/real-metrics.json`](../evaluations/real-metrics.json),
[`evaluations/language-model-metrics.json`](../evaluations/language-model-metrics.json).

### What works

- **The embedding carries individual identity.** With whole bark sequences held
  out, a 50-way dog-identity probe reaches **22.1% top-1 and 56.6% top-5**
  against chance of 2% and 10%. Without this control a cross-dog result could be
  noise; with it, the representation is demonstrably informative on real audio.
- **Bark-unit symbol sequences have learnable structure.** A trigram language
  model reaches **perplexity 2.88** on dogs it never saw, against **13.33** for a
  unigram model that ignores order. Shuffling the token order inside each
  held-out sequence raises perplexity to **7.18**, so most of the gain comes
  from sequential structure rather than token frequency. A small neural
  (embedding + MLP) language model lands at **2.97** on real sequences and
  **7.19** on shuffled ones, the same pattern.

### What does not work yet

- **Age group does not transfer across dogs from a single bark unit.** Five-fold
  dog-disjoint macro-F1 is 0.154 (measured features), 0.146 (AudioSet concepts),
  0.159 (YAMNet embedding) and 0.158 (fusion), against 0.102 for the
  majority-class baseline. Dog-level accuracy is 0.20-0.22 against 0.26 for the
  majority baseline, i.e. the models are not better than always guessing the
  most common age group once whole dogs are held out. Reporting this as a
  positive result would be dishonest; it is the honest state of the data.
- **Sequence position is at chance across dogs.** Predicting whether a unit is
  at the start, middle or end of its bark sequence gives balanced accuracy 0.374
  (measured features 0.381, AudioSet concepts 0.346, YAMNet embedding 0.361,
  fusion 0.374) against 0.333 for the majority baseline, and macro-F1 0.324
  against 0.279. Dog-level accuracy is 0.70 for fusion against 0.80 for the
  majority baseline. The macro-F1 gain comes with a large accuracy loss on a
  skewed label, so this is not a result to build on: a single bark unit does not
  carry its position in the sequence across individual dogs.
- **Pooled longitudinal correlation is confounded.** Training on a dog's earlier
  recordings and scoring its later ones gives a pooled Spearman of 0.886 but a
  median per-dog Spearman of -0.05. The pooled figure mostly reflects
  dog-level age offsets, not within-dog tracking, so it is reported as a caution
  rather than a finding.

## Why the negative result is informative

Age group is a property of a dog, and every held-out fold contains dogs whose
voices the model has never heard. The identity control shows the embedding does
carry individual information; the age task shows that a single bark unit does
not carry a dog's developmental stage across individuals. That points at the
next experiment rather than at a bigger model: aggregate over a session, use
sequence-level context (the parent bark sequence), and collect age labels with a
documented protocol.

## Feature definitions

| Feature | Definition |
| --- | --- |
| `duration_ms` | clip length after resampling |
| `peak_frequency_hz` | frequency bin of maximum mean power |
| `spectral_centroid_hz` | power-weighted mean frequency |
| `energy_db` | 10·log10 of mean frame power |
| `repetition_count` | energy bursts separated by at least 40 ms |
| `voiced_fraction` | share of loud frames with autocorrelation harmonicity >= 0.3 |
| `spectral_bandwidth_hz`, `spectral_rolloff_hz`, `spectral_flatness`, `spectral_flux` | standard spectral shape statistics |
| `f0_median_hz`, `f0_iqr_hz`, `hnr_db` | autocorrelation pitch and harmonic-to-noise ratio on loud frames |
| `zero_crossing_rate`, `crest_factor_db` | waveform statistics |
| `band_energy_1..8` | mean log mel energy in eight bands |

Every definition is implemented in `src/acis/audio/dsp.py` and covered by
`tests/test_real_audio.py`, which synthesises a 440 Hz WAV and checks that the
measured centroid lands on 440 Hz.
