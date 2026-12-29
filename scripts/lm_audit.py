"""Audit the token accounting behind the transcript language-model table.

The comparison only means something if every model scores the same tokens. The
n-gram, the MLP and the transformer all build their vocabulary from the training
dogs of the fold and then skip symbols they have never seen, so a held-out
symbol that is out of vocabulary is dropped from every model's denominator at
once - but only if the drop is the same for each. This records the counts
instead of assuming it: units, tokens, end-of-sequence tokens and out-of-
vocabulary tokens per fold, plus a hashed proof that no dog sits on both sides.

    python scripts/lm_audit.py --manifest data/canine/manifest.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from acis.dataset.canine import read_manifest
from acis.evaluation.real_audio import dog_folds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", default="evaluations/language-model-audit.json")
    args = parser.parse_args()

    path = Path(args.manifest)
    units = read_manifest(path)
    sequences = [list(unit.transcript) for unit in units]
    folds = dog_folds(units, folds=args.folds)

    per_fold = []
    for number, held_out in enumerate(folds, start=1):
        held = set(held_out)
        train_symbols = {token for i, unit in enumerate(units) if unit.dog_id not in held for token in sequences[i]}
        test_rows = [(unit.dog_id, sequences[i]) for i, unit in enumerate(units) if unit.dog_id in held]
        train_units = sum(1 for unit in units if unit.dog_id not in held)
        tokens = sum(len(sequence) for _, sequence in test_rows)
        out_of_vocabulary = sum(1 for _, sequence in test_rows for token in sequence if token not in train_symbols)
        per_fold.append(
            {
                "fold": number,
                "train_units": train_units,
                "test_units": len(test_rows),
                "train_dogs": len({unit.dog_id for unit in units if unit.dog_id not in held}),
                "test_dogs": len(held),
                "held_out_tokens": tokens,
                "held_out_eos": len(test_rows),
                "held_out_tokens_with_eos": tokens + len(test_rows),
                "held_out_oov_tokens": out_of_vocabulary,
                "train_vocabulary": len(train_symbols),
                "split_proof": hashlib.sha256(
                    "\n".join(sorted(held)).encode("utf-8")
                ).hexdigest()[:16],
                "dogs_on_both_sides": len(held & {unit.dog_id for unit in units if unit.dog_id not in held}),
            }
        )

    payload = {
        "manifest": {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
            "units": len(units),
            "dogs": len({unit.dog_id for unit in units}),
            "source": "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset",
            "licence": "CC BY-NC-SA 4.0 (research use)",
        },
        "folds": args.folds,
        "per_fold": per_fold,
        "totals": {
            "held_out_tokens_all_folds": sum(row["held_out_tokens"] for row in per_fold),
            "held_out_eos_all_folds": sum(row["held_out_eos"] for row in per_fold),
            "held_out_oov_tokens_all_folds": sum(row["held_out_oov_tokens"] for row in per_fold),
            "corpus_tokens": sum(len(sequence) for sequence in sequences),
            "corpus_eos": len(sequences),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
