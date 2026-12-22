# Data card: canine bark-unit corpus

## Source

`ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset` on Hugging Face,
described in "A Data-driven Approach to the Longitudinal Study of Canine Vocal
Pattern Development" (ACM Multimedia 2025).
Licence: **CC BY-NC-SA 4.0**. Research use only; not for commercial use.

## Contents

79,142 bark units from 55,718 bark sequences, 11.4 hours, 125 dogs, six breeds
(husky, pitbull, shiba inu, labrador, german shepherd, chihuahua). Per unit:
breed, age in months, developmental age group, parent sequence, timing offsets
inside the parent sequence, and an elemental bark-unit (EDBU) transcript.

## What this repository uses

Shards for dogs 76-125: 13,431 units from 50 dogs. Age groups in that slice:
adolescent 5,037; adult 2,495; senior 2,142; juvenile 2,113; puppy 1,644.

## Known limits

- **No context labels.** There is no play/separation/alert/food annotation, so
  the repository's context vocabulary cannot be evaluated on this corpus. Age,
  breed and sequence position are the labels that exist.
- **Age group is per dog.** A dog-disjoint split therefore asks the model to
  generalise a developmental stage to a voice it has never heard, which is a
  genuinely hard question, not a labelling bug.
- **Breed is nearly constant per dog.** Any breed score with dog-disjoint folds
  mostly measures unseen-breed generalisation.
- **Age labels are metadata, not annotation.** No inter-annotator agreement is
  reported upstream.
- **Licence is share-alike and non-commercial.** Do not redistribute the audio
  from this repository; fetch it from the source.

## Provenance in this repo

`scripts/fetch_canine.py` downloads and extracts the shards;
`acis.dataset.canine.build_manifest` converts the metadata table into
`manifest.jsonl`; `acis.features.extract` records a SHA-256 of every audio file
it measures, so a feature row can be tied back to the exact bytes it came from.
