# Decision log

## 2026-09-14 — Narrow the first release

**Decision:** build a species-specific context-analysis scaffold for domestic dogs.

**Reason:** the shared vision combines detection, identity, repertoire discovery, functional inference, semantics, generation, and cross-species alignment. Those are separate scientific questions. A narrow vertical slice has a falsifiable evaluation boundary.

## 2026-09-14 — Use observable labels

**Decision:** use `play_context`, `separation_context`, `alert_context`, `food_context`, `resting_context`, and `unknown`.

**Reason:** emotion and intent labels invite circular annotation and human projection. Observable context can be audited and independently reviewed.

## 2026-09-14 — Split by animal

**Decision:** the default evaluator holds out animals rather than random clips.

**Reason:** random clips can leak identity, session, room, device, observer, or trigger artifacts. Production studies should add site/device/session holdouts.

## 2026-09-14 — Keep the baseline transparent

**Decision:** standardized nearest centroid over six measured features.

**Reason:** the first bottleneck is data quality and leakage, not model scale. The baseline is easy to inspect, serialize, test, and replace.

## 2026-09-14 — No generated animal signals

**Decision:** generation and playback remain out of scope.

**Reason:** generated stimuli require welfare review, experimental controls, and species-specific safeguards. An unvalidated generator could cause harm and create false scientific confidence.

## 2026-12-22 - Measure real audio instead of trusting fixture summaries

**Decision.** Add a real audio front-end (`acis.audio`) and evaluate on a public
corpus of real dog vocalizations, rather than extending the fixture pipeline.

**Why.** The scaffold's numbers came from hand-written acoustic summaries. A
model tuned on those numbers says nothing about dogs. The public Canine Age
Transition Vocalization Dataset supplies real bark units with per-dog metadata
and a documented licence, which is enough to test the contracts on real signals
without pretending to have context annotations that do not exist.

**What it costs.** The corpus is CC BY-NC-SA 4.0, so results are research-only
until a differently licensed corpus exists. The audio is fetched by a script and
never committed. Embeddings need an optional TFLite runtime.

**What it buys.** Every claim in `evaluations/real-report.md` can be reproduced
from public files, and the negative result on cross-dog age prediction is
visible instead of hidden behind fixture scores.

**Alternatives rejected.** Training a model from scratch on the corpus (too
little data, no pretrained signal, slower); using a paid audio API (the project
stays free and offline); inventing context labels for public clips (would
fabricate ground truth).
