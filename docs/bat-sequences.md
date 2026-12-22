# Egyptian fruit bat: are call sequences language-like?

## Why bats

The canine corpus gave sequence work with symbolic transcripts someone else had
already produced. The bat corpus gives real audio, 250 kHz recordings, and calls
that are visibly multi-syllable - so the sequence can be built from the signal
rather than borrowed from an annotation file. It is also the only other
licence-verified corpus in this repository that is not a single short call.

## Licence constraint, stated up front

The release used here (`egyptian_fruit_bats_10k` on archive.org) is **CC BY-ND
4.0**: verbatim copies may be redistributed with attribution, but derivatives may
not be distributed. That means:

- the audio is fetched by `scripts/fetch_bats.py` and never committed;
- **nothing computed from the audio is committed either** - no per-clip syllable
  sequences, no embeddings, no feature files;
- what is committed is code, the aggregate tables in
  `evaluations/bat-sequences-report.md`, and the aggregate JSON next to it.

This is stricter than for the otter corpus and is deliberate: the ND clause is
about distributing adapted material, and a per-clip symbolic transcript of a
recording is adapted material.

## Method

1. `scripts/fetch_bats.py` reads the zip's central directory and pulls only the
   members it needs with HTTP range requests - 244 clips across 9 emitters, not
   5.2 GB.
2. `acis.audio.syllables.segment_syllables` splits each call with an adaptive
   energy threshold (5 ms frames, 15 ms minimum syllable, 12 ms minimum gap).
   Recordings are read at their native 250 kHz: resampling to 16 kHz would fold
   everything above 8 kHz into the audible band and destroy the signal.
3. Syllables are described by duration, peak frequency, spectral centroid and
   frequency slope, standardised and clustered into 8 symbols with k-means.
4. Two questions are then asked on the same folds:
   - is the symbol sequence more predictable than its symbol frequencies?
     (n-gram perplexity against a unigram model, plus the order-shuffled control)
   - does the order of symbols carry information about the emitter beyond how
     often each symbol appears? (unigram counts vs unigram + bigram counts)

## Results (244 clips, 9 emitters, 5 folds)

| Model | Held-out perplexity |
| --- | ---: |
| unigram (order ignored) | 6.83 |
| 2-gram | 4.69 |
| 2-gram, order shuffled | 5.65 |

Call sequences are more predictable than their symbol frequencies alone, and
shuffling the order gives most of that advantage back - the same pattern the bark
units showed, on audio nobody transcribed.

| Features | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| majority baseline | - | 0.164 |
| syllable counts (bag) | 0.387 | 0.459 |
| counts + bigrams (order) | 0.320 | 0.381 |

Order does **not** help identify the emitter. Dropping rare bigrams and raising
regularisation narrows the gap (-0.111 -> -0.067 -> -0.017 macro-F1) without ever
closing it. The honest reading: the sequence has structure, but the identity
information lives in which syllables a bat uses, not in their order.

## What this corpus cannot show

- Nine emitters from one colony. A result here is about these bats.
- The 10k release carries emitter only. The context and behaviour labels exist in
  the 44 GB release, whose licence is not set, so this cannot test whether a
  sequence predicts what the caller was doing - the question that would actually
  matter.
- Segmentation is a threshold, not a phonetic segmentation. A different threshold
  changes the symbol strings; the numbers are sensitive to that choice and the
  pipeline reports the threshold it used rather than tuning it against the label.
