# Real corpus, measured features only: 25 dogs

A run on freshly fetched audio, with no embeddings, to check that the corpus path
works without a TFLite runtime and to see what the measured features do alone.

Corpus: `ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset`, shard
`dogs_000076_000100`, CC BY-NC-SA 4.0, fetched not committed (60 MB, 4,254 bark
units, 25 dogs). Features measured by `acis.audio` in 4.9 s at 861 clips/s with
zero failures.

```bash
python -m acis.cli extract --build-manifest --metadata metadata.tsv \
  --manifest manifest.jsonl --dog-range 76 100 \
  --audio-root audio --features-dir features
python -m acis.cli eval-canine --manifest manifest.jsonl --features-dir features
```

Task: age group. Five folds, whole dogs held out.

| Model | macro-F1 | accuracy | balanced acc. | dog-level acc. | abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| majority baseline | 0.054 | 0.179 | 0.220 | 0.280 | - |
| measured features (26) | 0.136 | 0.177 | 0.160 | 0.200 | 0.947 |

Identity control: top-1 0.285, top-5 0.719 against chance of 0.04 and 0.20 (25-way,
whole recordings held out).

That line used to read 0.004 / 0.035, and the number was wrong: the probe read the
YAMNet embedding unconditionally, so on a machine without a TFLite runtime it
fitted an empty matrix and returned chance by construction. It now reads the
measured features when no embedding is loaded and refuses an empty block outright.
So the conclusion in the paragraph below changes with it: the 26 summaries do
carry a per-dog signature, and identity does not live only in the embedding. See
`evaluations/identity-control.md` for the honest split against the leaky one.

Read it plainly: the measured features beat the majority baseline per unit
(0.136 against 0.054) and lose to it at dog level (0.200 against 0.280), with 95%
of predictions abstained. That is the same negative result the 50-dog run reported
(macro-F1 0.159 against 0.102, dog-level 0.20-0.22 against 0.26), reproduced on a
different subset. Measured acoustics alone do not carry age group across dogs. Identity is a
different matter: the corrected control above finds it in the same summaries, so
the earlier reading that identity lives only in the embedding was an artefact of
the empty matrix, not a finding.

What changed in the code to make this run possible: `load_corpus` used to require
`meta.json` and the embedding matrix, so nothing could be scored on a machine
without a TFLite runtime. Embeddings are now optional; the model list drops the
specs whose blocks are missing and the report says which ran.
