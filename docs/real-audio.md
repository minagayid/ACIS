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

## The service measures audio too (23 Dec)

The scaffold's API used to serve predictions from the six hand-written summaries in
the annotation JSONL; it never opened a WAV. `POST /v1/audio` closes that: the body
is a WAV, the features come from `acis.audio`, and with `?recording_id=` the same
measurement feeds `predict_with_evidence`.

Run against the local service on two real recordings from Wikimedia Commons
(CC BY-SA 3.0, converted to 16 kHz mono with ffmpeg, not committed):

| Clip | Source | SHA-256 (16 kHz mono WAV) | Duration | Centroid | Peak | f0 median | Bursts | Voiced |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Barking of a dog | [Commons](https://commons.wikimedia.org/wiki/File:Barking_of_a_dog.ogg) | `437bd1b2…cbd82` | 2610 ms | 826 Hz | 469 Hz | 457 Hz | 3 | 0.82 |
| Barking of a dog 2 | [Commons](https://commons.wikimedia.org/wiki/File:Barking_of_a_dog_2.ogg) | `983556dd…56a36` | 8046 ms | 908 Hz | 875 Hz | 444 Hz | 7 | 0.96 |
| 440 Hz tone (control) | generated | — | 1000 ms | 440 Hz | 438 Hz | 444 Hz | 0 | 1.00 |

The tone is the sanity check the numbers need: a 440 Hz sine measures a 440 Hz
centroid, a 440 Hz peak and a 440 Hz median f0, so the measurement is not drifting.
The two barks differ from each other in every descriptor that matters (peak 469 vs
875 Hz, three bursts against seven), which is what "measured from the samples"
means in practice.

Asked to predict on the first bark, the service returns an abstention rather than a
label:

```
abstained: true
abstention_reason: out_of_distribution_heuristic
ood_flags: ["far_from_training_centroids"]
probabilities: {separation_context: 0.789, food_context: 0.135, alert_context: 0.055, play_context: 0.020}
evidence: {min_centroid_distance: 10.63, query_in_training_set: false, training_examples: 16}
```

That is the correct outcome: the loaded corpus is a 16-segment fixture, and a real
dog bark is far from its centroids. The route reports distance and neighbours
instead of inventing a context. Tests for the route are in
`tests/test_audio_route.py`; they assert the mechanics on a generated tone and the
abstention on out-of-distribution audio.

## Extractor cost, measured rather than guessed

`measure_features` on this machine (one core), after replacing the frame index
matrix with a strided view:

| Clip | Audio | Measure | Realtime factor |
| --- | ---: | ---: | ---: |
| bark 1 | 2.61 s | 3.8 ms | 690x |
| bark 2 | 4.02 s | 4.8 ms | 840x |
| 31 s (bark 1 tiled) | 31.3 s | 40 ms | 780x |

`read_wav` is 0.3 ms next to it, so at this clip length the pipeline runs about
190 clips per second and the DSP is not the bottleneck. The change that produced
the last 10-12% is in `acis.audio.dsp._frames`: it used to build an
`(frames x frame_length)` int64 index matrix and gather through it (2 MB per 4 s
clip, 16 MB per 31 s clip, plus the copy), and now returns a strided view. All 26
features are bit-identical before and after on both real clips, which is the
condition for calling it a speed-up rather than a change.
