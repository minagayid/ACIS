# Split audit: what each published table actually held out

Every table in this repository names a split. This file checks each one against
the line of code that builds the folds, because a label that the code does not
implement travels further than the number under it: a reader carries "dog-disjoint"
into a slide and leaves the number behind.

Method: for each published claim, find the function that produced it, read the key
the fold builder groups on, and record that key here. Not the docstring, not the
table header. Where a table cannot be re-measured on this machine because a
runtime is missing, it says so and is marked as standing on a weaker split than
its label.

| Published claim | Code that builds the folds | Key the folds group on | Verdict |
| --- | --- | --- | --- |
| `real-report.md`, `sequence-position-report.md`, README age/breed/position rows | `real_audio.py:254` `dog_folds(dataset.units, folds=folds)` | `unit.dog_id` | dog-disjoint, as labelled |
| `abstention-sweep.md` | `scripts/abstention_sweep.py` via `dog_folds` | `unit.dog_id` | dog-disjoint, as labelled |
| `age-from-sequences.md` | `scripts/age_from_sequences.py` via `dog_folds` | one stub per dog | dog-disjoint, as labelled |
| `language-model-report.md` (perplexity table) | `nlp/evaluate.py:36` `dog_folds(units, folds=folds)` | `unit.dog_id` | dog-disjoint, as labelled |
| `language-model-report.md` (closed-set identity) | `nlp/evaluate.py:218` `stratified_folds` per dog | sequences within one dog | within-dog by design; the report says "every dog keeps a language model of its own" |
| `sequence-encoder-report.md` | `sequence_encoder.py:269` `dog_folds(units, folds=folds)` | `unit.dog_id` | dog-disjoint, as labelled |
| `bat-sequences-report.md` | `bat_sequences.py:101` `stratified_folds(emitters, ...)` | stratified across emitters, so clips of one emitter appear in every fold | clip-level, and the report says "every fold holds out whole clips, not emitters" |
| `identity-control.md` | `real_audio.py:evaluate_identity_control` | `unit.recording_id` | session-disjoint, as labelled after the 2026-12-25 correction |
| `multispecies-report.md`, README otter table | `multispecies.py:399` `group_folds(clipset.groups)` | `pseudo_session(clip_id) | near-duplicate cluster` | **mislabelled**: 401 groups for 441 clips, 383 of them singletons, so the split was close to clip-level |
| `example-report.md` | fixture corpus | animal id | grouped by animal, and the report calls it a contract demo |

## The one that was wrong, and what changed

The otter "group-disjoint" column was produced with near-duplicate clustering on.
The cluster id was appended to the group key, so almost every clip became a group
of its own: 383 of 401 groups held a single clip. A split where 95% of test items
are alone is a clip-level split with a stricter-sounding name, which is why that
row (0.480) sat so close to its clip-level neighbour (0.553).

Fixed in `c2c15bc`: the manifest carries the recording key the filenames already
encode (`Audio S007_bark.wav` -> `S007`), and `embed_manifest` prefers the
numbering-based session key when the collection has one, because a session block
is coarser than a recording and can never split a recording across folds. Measured
features then read 0.553 clip-level, 0.532 recording-grouped, 0.193 with ten
consecutive recordings held out, against a 0.004 majority baseline. The 0.193 is
the number to quote.

Not re-measurable here: the YAMNet embedding, AudioSet and fusion rows need a
TFLite runtime this machine does not have. They stand as earlier numbers measured
under the split described above, which was weaker than its label. That status is
permanent until someone re-runs them: they are weaker-split numbers, not numbers
awaiting a fix, and they should be quoted with the caveat rather than as the
strictest available figure.

## A class of failure, not an incident

Three numbers in this repository came from code that ran cleanly and answered a
different question than the label said:

1. **An empty feature block, fitted.** `evaluate_identity_control` read the YAMNet
   embedding unconditionally; without a runtime that matrix has zero columns, so
   the probe fitted nothing and returned chance by construction. The same pattern
   was in `evaluate_labels`, which fitted `audioset`/`embedding` blocks of width
   zero instead of skipping them. Both now skip or raise, and both name the block
   they scored in their output.
2. **A split key that made every item its own group.** The otter case above.
3. **A grouped split that could not be stricter than a clip split.** A corpus with
   one clip per recording makes recording-grouping a no-op; only the session
   heuristic is stricter, and it has to be preferred for that reason.

The rule that follows: every reported number names the key its folds grouped on,
and every "at chance" result names the block it scored. A number that cannot name
either is not a result yet.
