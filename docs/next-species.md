# What a second species would unlock

Written 2026-12-22, so whoever picks this up next does not have to re-derive it.

## The blocker, in one sentence

Cross-species transfer needs two species that each have (a) a licence verified from
a primary source and (b) labels for the same axis - call function or type. Today
exactly one source satisfies both: the giant otter corpus (CC BY 4.0, 21 types,
441 unique clips). With one species there is no "train on A, test on B", only a
within-species baseline, which is what `evaluations/multispecies-report.md` holds.

## What the zebra finch licence would buy

The figshare deposit (article 11905533, Elie & Theunissen) holds 3,405 recordings
across 11 call types with functional names: distance call, aggressive call,
begging sequence, nest call, tet call, thuck call, whine call, distress call,
song. It is 67 MB. It is the cheapest path to a second labelled species, and it
turns on the moment a licence appears on that record: the project does not write
to depositors, so the absence of a licence is recorded as an absence, not chased.

With it, three experiments become possible that cannot be run today:

1. **Cross-species function transfer.** Train on otter types, test on finch types
   mapped to a shared function axis (contact/cohesion, aggression/threat,
   begging/food, distress/isolation). Report macro-F1 on the held-out species
   against the majority baseline and a shuffled-label control, with the mapping
   table published so a reader can disagree with it.
2. **A shared-space test with no training at all.** Score every clip with YAMNet's
   AudioSet concepts and ask whether the concept profile of a "contact call"
   overlaps across the two species more than a shuffled pairing does. This is the
   cheapest possible answer to "is there a shared acoustic space", and it needs
   no labels beyond the two sets we would already have.
3. **A per-species honesty check.** The canine work showed embeddings beat
   measured features there and lost to them on otters. Two more species tells us
   whether that is a property of the corpus size or of the animals, which is the
   kind of thing that decides whether the next month goes into embeddings or into
   better features.

## What it would still not settle

- Two species is not a shared space. A positive result is a hypothesis for a
  third, not a conclusion; a negative one is still informative.
- The finch clips are short, single-call recordings from a lab colony; the otters
  are field recordings with hydrophones in the mix. A difference between species
  may be a difference between recording setups. Any result must be reported with
  that confound named.
- Function labels are the depositors' categories, not experimentally verified
  function. The repository's guardrail holds: association, not translation.

## The other route, if the finch answer is no

The dog corpus has the labels this project was designed around (aggression, play,
contact) and no licence statement. Establishing its terms would give a much better
second species than the finches, because the label axis matches the repository's
own context vocabulary. That means contacting the Earth Species Project or reading
the deposit agreement on the archive.org item, which is a slower, less certain
path than one figshare message.
