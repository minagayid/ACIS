# ACIS Context Lab

[Run the context lab](#quick-start) · [Read scientific limits](#scientific-guardrails) · [Explore the research question](#research-question-for-the-first-vertical-slice) · [Check how each number's split was audited](evaluations/split-audit.md)

ACIS Context Lab is a small, reproducible research scaffold for studying animal vocalizations in context.

![ACIS Context Lab quick reference showing how to check annotated recordings](docs/previews/quick-reference.jpg)

*Quick reference · Save [the interactive guide](docs/previews/guide.html) and open it locally to copy the example. Follow the setup steps below first.*

## Read a synthetic evaluation

```mermaid
flowchart LR
    A["Example corpus"] --> B["Validation"] --> C["Held-out evaluation"]
    B --> D["Review report"]
    style A fill:#16324f,stroke:#16324f,color:#fff
    style C fill:#d1fae5,stroke:#0f766e,color:#134e4a
```

Run the two quickstart commands after installing the package. Open `evaluations/example-report.md` and check how the split separates subjects. Synthetic examples demonstrate the reporting pipeline and cannot establish what an animal meant.

It is the first, deliberately narrow slice of the Animal Communication Intelligence System (ACIS) vision from the shared design conversation. The project starts with domestic dogs, observable context labels, transparent acoustic features, subject-disjoint evaluation, evidence retrieval, threshold-based uncertainty handling, and a human review loop. The same contracts can now route independent baselines for multiple species without pretending that their acoustic spaces are interchangeable.

It does **not** translate animal language, infer private emotions, or generate animal signals. A model prediction is a hypothesis about an observed association. Establishing communicative function requires controlled experiments and independent replication.

## What is included

- Separate recording and annotation contracts with provenance.
- JSONL examples that are safe to commit because they contain metadata only, not recordings.
- WAV validation and interval checks.
- Deterministic acoustic feature extraction measured from real WAV audio.
- Pretrained YAMNet (AudioSet) embeddings and concept scores behind a small interface.
- A real-corpus track: dog-disjoint evaluation on 13k bark units from a public dataset.
- Language models over symbolic bark-unit transcripts - n-grams, a numpy MLP, and an optional
  transformer (`pip install '.[lm]'`) - each with an order-shuffled control.
- Animal/session/site-aware splits to reduce leakage.
- A transparent nearest-centroid baseline with threshold-based abstention.
- Nearest-example retrieval so predictions are inspectable.
- Evaluation metrics for macro-F1, balanced accuracy, Brier score, and majority-class comparison.
- A dependency-free JSON HTTP service and CLI, with a `POST /v1/audio` route that measures a WAV from the request body.
- Optional species-routed baselines with species/population/region/habitat metadata.
- Data/model cards, annotation guidance, a protocol outline, and an adversarial decision log.

## Research question for the first vertical slice

> On short domestic-dog vocalization segments, can a transparent acoustic baseline predict a small set of operationally defined contexts on unseen animals, while exposing uncertainty and evidence?

The initial labels are intentionally behavioral and operational:

| Label | Operational definition |
| --- | --- |
| `play_context` | Play activity is visibly or explicitly documented. |
| `separation_context` | Owner absence, departure, or reunion is documented. |
| `alert_context` | The animal responds to a sound, person, object, or environmental event. |
| `food_context` | Food preparation, feeding, or food anticipation is documented. |
| `resting_context` | No target stimulus is present and the animal is resting or neutral. |
| `unknown` | Evidence is insufficient, contradictory, or not visible. |

## Quick start

Requires Python 3.10 or newer. Run these commands from the repository root.

Create and activate a virtual environment first (macOS/Linux):

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, create the environment with `python -m venv .venv`, then use
`.\.venv\Scripts\Activate.ps1` instead of the `source` command. If your shell blocks
activation, use `.\.venv\Scripts\python.exe` in place of `python` below; no policy
change is required. For the multi-line commands below, join each command into a
single line and omit the trailing backslashes when using PowerShell.

After activation (or using the virtual environment\'s Python directly), install
the development extra and run the example commands:

```bash
python -m pip install -e ".[dev]"
python -m acis.cli validate \
  --recordings data/examples/recordings.jsonl \
  --annotations data/examples/annotations.jsonl
python -m acis.cli evaluate \
  --recordings data/examples/recordings.jsonl \
  --annotations data/examples/annotations.jsonl \
  --allow-synthetic \
  --output evaluations/example-report.md
```

Start the local service with the example corpus loaded:

```bash
python -m acis.cli serve \
  --recordings data/examples/recordings.jsonl \
  --annotations data/examples/annotations.jsonl \
  --allow-synthetic
```

Then inspect it:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/examples/seg_0001
```

The service is intentionally local and in-memory. It is an API boundary for experiments, not a production deployment.

The service no longer reads acoustic summaries out of the annotation JSONL:
`POST /v1/audio` takes a WAV in the request body, measures it with `acis.audio`
(the same code path the corpus runs use), and predicts from that measurement when
the recording is registered. See [`docs/api.md`](docs/api.md) for the route.

**What the service's context prediction is, plainly.** The six labels
(play/separation/alert/food/resting/unknown) are demonstrated on a 16-segment
fixture corpus. No public corpus carries those operational labels with a licence
this project could verify, so the model behind them is a contract demonstration,
not a trained result - and the API now says so itself: `/health` reports
`training_dataset: synthetic_fixture`, and every prediction carries
`trained_on` plus `context_claim: "contract demonstration only: no real corpus
carries these context labels yet"`. Real audio is measured end to end and real
corpora are evaluated (age group, breed, species), but not on these labels.
The route has now also been run on real bark segments - 263 segments from 25 dogs
of the canine corpus, posted to `POST /v1/audio` - and the result is reported in
[`evaluations/context-real-segments.md`](evaluations/context-real-segments.md):
92.8% of them were abstained on, 210 of those because they sat far from every
training centroid. That is the model saying it does not know these animals, which
is the honest outcome for a fixture-trained model, and it is not an accuracy
number because these clips carry no labels for these contexts.

Start the service with `--allow-synthetic` only for a contract demo; use `--model`
with an artifact trained from a separate training manifest for a real holdout
workflow.

## Real audio in four commands

```bash
python scripts/fetch_models.py                       # YAMNet, 16 MB, Apache-2.0
python -m acis.cli measure --audio clip.wav \
  --model data/models/yamnet/yamnet.tflite --labels data/models/yamnet/labels.txt

python scripts/fetch_canine.py --dogs 76-125         # public corpus, not committed
python -m acis.cli eval-canine --manifest data/canine/manifest.jsonl \
  --features-dir data/canine/features                # dog-disjoint evaluation
python -m acis.cli lm --manifest data/canine/manifest.jsonl   # transcript language models
```

`pip install -e ".[audio,embedding]"` adds numpy and a TFLite runtime; without
them the standard-library contracts and tests still run.

## What the real corpus showed

On 13,431 real bark units from 50 dogs, with whole dogs held out:

- the YAMNet embedding separates individual dogs (50-way top-1 22.1%, top-5
  56.6% against 2% / 10% chance), so the representation is informative;
- bark-unit symbol sequences are predictable: trigram perplexity 2.88 against
  13.33 for a unigram model, and 7.18 once token order is shuffled;
- age group does **not** transfer across dogs from a single bark unit
  (macro-F1 0.159 against 0.102 for the majority baseline, dog-level accuracy
  0.20-0.22 against 0.26);
- where a unit sits in its bark sequence (start / middle / end) comes back at
  chance once whole dogs are held out: balanced accuracy 0.374 against 0.333 for
  the majority baseline, and dog-level accuracy 0.70 against 0.80. That is a
  negative result and is reported as one;
- the 26 measured features carry a per-dog signature on their own: identity
  control top-1 0.285 and top-5 0.719 against 0.040 / 0.200 chance over 25 dogs,
  with whole recordings held out (see
  [`evaluations/identity-control.md`](evaluations/identity-control.md)). The
  earlier published number for this control, 0.004, came from a probe that fitted
  an empty matrix when no TFLite runtime was present, and was corrected rather
  than kept.;
- age group is not recoverable from bark-sequence statistics either. Per-dog
  sequence features (38 of them: symbol frequencies, transition entropy, length,
  repeat rate, with means and spreads) give dog-level 0.400 against 0.280 for the
  majority label on five dog-disjoint folds, but the difference is +0.120 with a
  95% interval of -0.120 to +0.360 that includes zero, a permutation p of 0.104,
  and leave-one-dog-out is worse than the baseline (0.320 against 0.400). See
  [`evaluations/age-from-sequences.md`](evaluations/age-from-sequences.md).

## A pretrained encoder on the same bark sequences (negative result)

The sequence work above uses n-grams. The obvious next question is whether a
strong open encoder does better. It does not, and the way it fails is informative.

| Feature set | macro-F1 | balanced acc. | acc. | dog-level acc. |
| --- | ---: | ---: | ---: | ---: |
| unigram bag (order-blind) | 0.233 | 0.230 | 0.299 | 0.312 |
| static encoder, ordered | 0.237 | 0.231 | 0.296 | 0.328 |
| static encoder, order shuffled | 0.237 | 0.231 | 0.296 | 0.328 |
| MiniLM encoder, ordered | 0.232 | 0.230 | 0.281 | 0.360 |
| MiniLM encoder, order shuffled | 0.224 | 0.222 | 0.273 | 0.352 |
| majority baseline | 0.094 | - | - | 0.296 |

6097 units from 125 dogs, at most 60 units per dog, five folds holding out whole
dogs. Age group, the label the earlier run already failed to predict across dogs.

Two things this run settles. A static encoder (potion-base-8M, mean-pooled token
vectors) cannot see order by construction, and its ordered and shuffled scores are
identical to four decimals - which is the check that the control is wired correctly,
not a result. MiniLM, which runs attention, does separate ordered from shuffled,
but only by 0.008 macro-F1, and the whole gain over a bag of symbols is +0.048 at
dog level and -0.001 per unit. On this corpus, with these labels, the pretrained
encoder is not the thing that was missing; the label is.

Run it: `python -m acis.cli encode-eval --metadata data/canine/metadata.tsv`.
Models are fetched, never committed; see `acis.evaluation.sequence_encoder`.
Full table: [`evaluations/sequence-encoder-report.md`](evaluations/sequence-encoder-report.md).

## Call sequences as language: Egyptian fruit bats

The bat corpus (CC BY-ND 4.0) lets the sequence work run on real audio rather than
an annotation file: calls are segmented into syllables with an energy threshold,
clustered into symbols, and then asked the same two questions as the bark units.
Because the licence forbids distributing derivatives, only code and aggregate
tables are committed - no per-clip sequences, no feature files.

| Model | Held-out perplexity |
| --- | ---: |
| unigram (order ignored) | 6.83 |
| 2-gram | 4.69 |
| 2-gram, order shuffled | 5.65 |

Call sequences are more predictable than their symbol frequencies, and shuffling
the order gives most of that back. But order does not identify the caller: a bag of
syllables reaches macro-F1 0.387 while adding bigrams drops it to 0.320, and
regularising narrows the gap (-0.111 -> -0.017) without closing it. The sequence
has structure; the identity lives in which syllables a bat uses, not their order.
Details and limits: [`docs/bat-sequences.md`](docs/bat-sequences.md).

## Multi-species status

The repository now carries a multi-species manifest (`acis.dataset.multispecies`)
that records the licence, the licence URL, the evidence it was read from and a
SHA-256 per clip. The audit in [`docs/licence-audit.md`](docs/licence-audit.md)
lists every source as usable or blocked.

**Cross-species transfer is blocked, and that is a result.** Exactly one source
has both a verified licence and functional labels: the giant otter corpus
(CC BY 4.0, 21 vocalization types, 441 unique clips). The sources with the labels
this project most wants - dog barks with aggression/play/contact, zebra finch
calls with distance/aggressive/begging types - carry no licence statement I could
verify, so nothing from them is fetched or committed. Running "train on species A,
test on species B" with one species would be a fiction.

### Giant otter function baseline (one species)

The otter collection publishes no session or individual key, so the first version
of this baseline used clip-level folds, which flatter a model. It now also runs a
stricter split: near-duplicate clips are clustered from their log-mel fingerprints
and consecutive file numbers are treated as pseudo-sessions, so no group straddles
two folds. Both are reported, because a number that only survives the easy split
is not a number.

| Model | Clip-level folds | Group-disjoint folds | Group-disjoint + augmentation |
| --- | ---: | ---: | ---: |
| majority baseline | 0.006 | 0.003 | 0.003 |
| measured features | **0.553** | 0.480 | **0.485** |
| AudioSet concepts | 0.294 | 0.253 | 0.272 |
| YAMNet embedding | 0.364 | 0.328 | 0.374 |
| fusion | 0.428 | 0.376 | **0.434** |
| shuffled-label control | 0.054 | 0.054 | 0.054 |

Macro-F1, five folds. The stricter split costs about seven points on measured
features; augmentation buys them back for the embedding (+0.046) and for fusion
(+0.059), which ends up slightly above its own clip-level score.

**That group-disjoint column was not as strict as it looked, and this table is
partly superseded.** With near-duplicate clustering switched on, the cluster id
was appended to the group key, so almost every clip became a group of its own:
401 groups for 441 clips, 383 of them singletons. A split where 95% of test items
stand alone is a clip-level split with a stricter name. Re-run on the current code with the manifest's own keys, measured
features score:

| Split | Macro-F1 |
| --- | ---: |
| clip-level | 0.553 |
| recordings held out | 0.532 |
| ten consecutive recordings held out (strictest available) | **0.193** |
| majority baseline, same folds | 0.004 |

So 35% of the clip-level figure survives the strictest split, and the number to
quote for measured features on this corpus is **0.193**, not 0.553. The embedding
and fusion rows above could not be re-measured here (no TFLite runtime on this
machine) and stand as the earlier run's numbers under a split that was weaker than
its label. That is a property of those numbers, not a pending task: until someone
runs them on a stricter split, they are the weaker-split numbers and should be
quoted with that sentence attached. See [`evaluations/otter-splits.md`](evaluations/otter-splits.md).

Every other published table was checked the same way - the fold-building line read,
the grouping key recorded next to the number - in
[`evaluations/split-audit.md`](evaluations/split-audit.md). One table was
mislabelled (this one); the rest hold out what they claim. The shuffled-label
control stays at 0.054 either way, so the signal is not an artefact of the split.

Two facts about this corpus that a reader should have. Every recording is stored
twice in the collection (spaces and underscores in the filename) and the manifest
hashes and drops the second copy: 882 files in, 441 unique clips. And near-duplicate
clustering finds 369 clusters among those 441 clips, including one cluster of 40
clips - the collection reuses stretches of the same recordings, which is exactly
what clip-level folds would leak.

Full tables: [`evaluations/multispecies-report.md`](evaluations/multispecies-report.md).

The negative results are reported as negative results. Details and caveats:
[`docs/real-audio.md`](docs/real-audio.md).

## Repository layout

```text
configs/                    Example label and baseline configuration
data/examples/              Metadata-only example corpus
docs/                       Scientific, annotation, governance, and design notes
evaluations/                Generated report location and fixtures
schemas/                    JSON Schema contracts
src/acis/                   Python package
tests/                      Standard-library unit and contract tests
```

## Scientific guardrails

The repository enforces the following vocabulary in its documentation and API responses:

- `associated_context`, not “meaning”;
- `hypothesis`, not “translation”;
- `predictive_confidence`, an uncalibrated baseline score until calibration is demonstrated, not a probability of animal intent;
- `abstained`, when evidence is weak or out of distribution. Abstention is a safety
  property, not an accuracy knob: the sweep in
  [`evaluations/abstention-sweep.md`](evaluations/abstention-sweep.md) raises the
  threshold from 0 to 0.95 on the real canine corpus and selective accuracy never
  rises above the all-answer accuracy - at 0.6 the model answers 6.6% of units and
  is right 11.0% of the time, against 17.7% when it answers everything. So the
  default keeps the model quiet rather than making it sharper, and this repository
  does not claim the second;
- `evidence`, with retrievable examples and metadata provenance.

Do not use random clip-level splits. Clips from one session can share identity, room acoustics, equipment, background events, and observer behavior. The example evaluator splits by animal and keeps session/site metadata attached for later audits.

Before claiming that a signal has a communicative function, use a preregistered, welfare-reviewed, randomized playback or interaction study with matched controls, blinded scoring where possible, predefined outcomes, and replication. See [`docs/research-protocol.md`](docs/research-protocol.md).

## Development

```bash
python -m unittest discover -s tests -v
python -m compileall -q src
```

The test suite uses only the Python standard library. Optional development tooling is declared in `pyproject.toml`.

## Scope roadmap

1. Freeze an annotation ontology and collect a consented, subject-disjoint dog corpus.
2. ~~Replace measured-feature fixtures with a canonical audio preprocessing pipeline.~~ Done: `acis.audio` measures real WAV files and adds pretrained embeddings.
3. Add independent annotators, agreement statistics, and negative/background windows.
4. Add device/site holdouts and shortcut-learning diagnostics.
5. Add calibrated models and out-of-distribution monitoring after the data contract is stable.
6. Design a controlled behavioral validation study before any functional claim.
7. Treat dialects, sequence structure, synthetic signals, cross-species comparison, and generation as later research questions—not MVP capabilities.

See [`docs/multispecies.md`](docs/multispecies.md) for the expansion workflow and
[`configs/multispecies_baseline.json`](configs/multispecies_baseline.json) for
the species-routed configuration.

## License

MIT. See [`LICENSE`](LICENSE).
