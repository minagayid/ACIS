# Licence audit: multi-species audio

Purpose: decide what may be committed, what may only be fetched, and what must be
left alone, before any multi-species experiment runs. The rule used throughout:
the licence is recorded **per clip** in the manifest, because a collection tag can
be wider than what an upstream source allows, and a licence mistake is the one
thing in this project that a later commit cannot undo.

Verified against primary sources on 2026-12-22. "Unverified" means the source
carries no licence statement that I could read, not that the data is forbidden;
it is simply not usable until someone establishes the terms.

| Source | Species | Labels | Licence | Redistribution | Commercial | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Giant otter (PLOS ONE 0112562) | *Pteronura brasiliensis* | 22 vocalization types, functional names (contact call, isolation call, begging call, growl, whistle, ...) | CC BY 4.0 | allowed with attribution | allowed | **usable** |
| Macaque coo calls (archive.org `macaque_coo_calls`) | *Macaca mulatta* | individual (annotation file not yet obtained) | CC0 1.0 | allowed | allowed | audio usable, **labels unresolved** |
| Egyptian fruit bat 10k (archive.org `egyptian_fruit_bats_10k`) | *Rousettus aegyptiacus* | emitter id only (the 10k subset has no context/behaviour labels) | CC BY-ND 4.0 | verbatim copies only, **no distributed derivatives** | allowed | **usable, with the ND restriction** |
| Dog barks (Yin & McCowan 2004) | *Canis lupus familiaris* | 3 contexts: aggression, play, contact | **unverified**, re-checked 2026-12-25: archive.org items `dog_barks` and `dog-barks-raw` carry no `licenseurl` and no `rights` field; the Earth Species Project library README describes the data and asks for a citation but states no terms; a third-party Hugging Face mirror declares `cc-by-4.0` for the whole collection, which is the mirror's claim, not the holder's | unknown | unknown | **blocked** |
| Zebra finch (figshare 11905533) | *Taeniopygia guttata* | 11 call types, functional names | **unverified** (figshare record returns no licence: default all rights reserved) | unknown | unknown | **blocked** |
| Birds / NIPS4B (archive.org `bird_songs`) | 87 species | species | **unverified** | unknown | unknown | **blocked** |
| Orca (Orcasound, archive.org `orcas_classification`) | *Orcinus orca* | call present / absent | **unverified** | unknown | unknown | **blocked** |
| ESC-50 | 50 classes, 10 animal | class | CC BY-NC 3.0 for the compilation; each clip is a Freesound recording with its own licence | allowed, non-commercial | **no** | usable for research only, per-clip variance |
| FSD50K (Zenodo 4060432) | 200 AudioSet classes | class | per-clip Freesound licences | varies | varies | not used (30+ GB, per-clip work) |
| AudioSet | many | labels + ontology | audio not redistributable (YouTube-derived) | **no** | no | ontology used through YAMNet only |
| Xeno-canto | very many | recording metadata | per-recording CC licence, varies by clip | varies | varies | **blocked**: API v3 requires an account key |
| Watkins marine mammal (WHOI) | marine mammals | — | not read (WHOI page failed to load, TLS error) | unknown | unknown | **blocked pending reading** |

## Re-check: the dog corpus (2026-12-25)

The six-label context model in this repository is a contract demonstration on a
16-segment fixture, and the one corpus that would change that is the dog bark
collection with aggression / play / contact labels. It was re-read before use
rather than assumed blocked:

* archive.org `dog_barks` (694 recordings) and `dog-barks-raw` (4,672) both
  return metadata with **no `licenseurl` and no `rights` field**; the uploader is
  `radek@earthspecies.org` and the collection is `earth-species-project`;
* the Earth Species Project library page for the dataset (`dogs/README.md`)
  describes the recording setup, links both archive items and asks for a
  citation. It states no licence and no terms of use;
* a Hugging Face mirror (`cgeorgiaw/animal-sounds`) declares `license:
  cc-by-4.0` for the whole collection. A mirror is not the holder, and its card
  gives no evidence of authority to relicense, so it is not treated as terms;
* the 2004 paper's data-availability statement was **not** verified: the
  publisher page is paywalled, so this audit makes no claim either way about it.

### The unblock path, recorded for the day it is worth spending

Who: the dataset holder. Both archive.org items are uploaded by
`radek@earthspecies.org` into the `earth-species-project` collection, and the
Earth Species Project library page is the closest thing to a distributor.

What to ask: written terms for `dog_barks` (694 recordings) and `dog-barks-raw`
(4,672), covering research use, local computation of derived features, and
publication of aggregate metrics and of a model trained on it - the same three
things this audit asks of every source. A one-line statement on the item itself,
or a short written reply, is enough; a general "open for research" is not, because
it does not say what may be published.

What happens then: the manifest builder already reads the three contexts from the
filenames (`dogs_label`), the evaluator already has a `context` task that refuses
an unlabelled corpus, and `evaluations/context-real-segments.md` already measures
the route on real segments. So a stated licence would turn the six-label model
from a contract demonstration into a real result in one run, dog-disjoint.

No request has been sent. Sending one is the user's call, from his own mailbox.

Under the rule in this document - no stated terms means the corpus stays out -
the dog collection is not fetched and not used. The context model stays a
fixture demonstration, and the limit is written into
`evaluations/context-real-segments.md` instead of being papered over.

## What the audit changed

1. **The best labels have the weakest licences.** The dog corpus carries exactly
   the three contexts this repository was built around (aggression, play,
   contact) and the finch corpus carries functional call types, but neither has a
   licence statement I can point to. Both are excluded from manifests and
   nothing from them is committed.
2. **The bat collection the parent asked for is only partly labelled.** The
   licence-verified 10k subset carries emitter id, not context or behaviour; the
   context-labelled 44 GB release has no licence set on archive.org and the
   figshare deposit returns no licence either. So bats can currently support an
   individual-recognition test, not a function test, unless the 44 GB release's
   terms get established.
3. **CC BY-ND constrains more than it first appears.** For bats, unmodified
   copies may be redistributed with attribution, but distributing derivatives
   (including derived feature or embedding files) is not clearly permitted, so
   the discipline is: fetch, compute locally, commit only the manifest metadata
   (labels, hashes) and aggregate metrics.
4. **Only one licence-clean species carries function labels today**: the giant
   otter, with 22 types across 882 clips.

## Manifest as built

`python -m acis.dataset.multispecies.build_manifest` writes one row per clip with
`clip_id`, `source`, `species`, `label`, `label_kind`, `licence`, `licence_url`,
`licence_evidence`, `redistribution`, `audio_path`, `sha256`, `bytes`.

### Duplicates and label count, stated explicitly

The otter collection stores every recording **twice**, once with spaces in the
filename (`Audio S001_bark.wav`) and once with underscores (`Audio_S001_bark.wav`).
The bytes are identical, so the manifest builder hashes each file and drops the
second copy: 882 files in, 441 unique clips out, 441 duplicates dropped. Without
that step the same recording would sit on both sides of a split and inflate every
score.

The published description of the corpus reports 22 vocalization types. This copy
contains **21 distinct types**. The filename variants above are not the reason -
they are the same 21 types written twice - so one type described in the paper is
absent from this release, and I am not naming which one because I have not read
the paper's table. The 21 types present are: bark, begging call, begging scream,
begging scream gradation, close call, contact call, contact call gradation,
ascending scream, growl, hah, hum, hum gradation, hum short, isolation call,
snort, suckling call, underwater call, wavering scream, whine, whistle, whistle
double.

Current state (fetched, not committed):

- 441 unique giant otter clips over 21 function labels, CC BY 4.0, one SHA-256 per clip;
- macaque audio is fetched and clean (CC0) but its label column is unresolved, so
  it is excluded from the manifest until the upstream annotation file is read;
- bats are declared but not fetched: the HF mirror is 2.2 GB and the archive zip
  is 5.2 GB, and their label (emitter) does not answer the function question.

## What is needed before a cross-species function experiment

A second species with **both** a verified licence and functional labels.

The rule here is that **no outreach is made** to depositors, archives or data
owners. If a licence is not stated on the record, the answer is that we do not
have it, and the block is written as it stands. A corpus becomes usable when its
licence appears on the record itself, or when a copy of the data arrives with its
licence stated alongside it.

Candidates, none of them currently usable:

1. The dog corpus (Yin & McCowan) - the right labels (aggression, play, contact),
   no licence statement on the archive.org item and none in the paper;
2. The zebra finch deposit on figshare - 11 functional call types, 67 MB, and the
   record returns no licence (default: all rights reserved);
3. Xeno-canto - per-recording CC licences, but the API needs an account key, and
   creating one is a sign-up, not a licence question;
4. Within one species, as a baseline, with the cross-species question reported as
   blocked rather than faked - which is what `evaluations/multispecies-report.md`
   does.
