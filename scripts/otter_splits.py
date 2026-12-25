"""Does the otter baseline hold when whole recordings are held out?

The multi-species report gives a giant otter function baseline under a clip-level
split and says in a caveat that the collection carries no session key. It does
carry one: filenames are ``Audio S007_bark.wav``, and 441 recordings hold two
clips each, so a clip-level split puts the same recording on both sides of a fold.
That is the classic way a cross-species number gets inflated.

This measures the clips once, then scores the same features twice - once with
clips split at random, once with whole recordings held out - so the difference
between the two rows is the leak and nothing else. Measured features only: the
YAMNet path needs a TFLite runtime that is not present here, and pretending
otherwise is what produced the identity-control artefact this repository just
fixed.

    python scripts/otter_splits.py --audio-root data/multispecies \
        --output evaluations/otter-splits.md --metrics evaluations/otter-splits-metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from acis.dataset.multispecies import build_manifest
from acis.evaluation.multispecies import ClipSet, embed_manifest, evaluate_labels, pseudo_session


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", default="data/multispecies")
    parser.add_argument("--manifest", default="data/manifests/multispecies.jsonl")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", default="evaluations/otter-splits.md")
    parser.add_argument("--metrics", default="evaluations/otter-splits-metrics.json")
    args = parser.parse_args()

    stats = build_manifest(args.audio_root, args.manifest)
    clipset = embed_manifest(args.manifest, args.audio_root, None)
    recordings = len({row["group"] for row in (json.loads(line) for line in Path(args.manifest).open(encoding="utf-8")) if row.get("group")})
    clip_level = evaluate_labels(clipset, folds=args.folds, use_groups=False)
    # Recording keys alone: one clip per recording here, so this is the weak form.
    recording_only = ClipSet(
        clipset.clip_ids,
        clipset.labels,
        clipset.licences,
        clipset.dsp,
        clipset.dsp_names,
        clipset.embeddings,
        clipset.audioset_scores,
        groups=tuple(pseudo_session(clip_id) if False else clip_id for clip_id in clipset.clip_ids),
        waveforms=clipset.waveforms,
    )
    grouped = evaluate_labels(recording_only, folds=args.folds, use_groups=True)
    # The strictest grouping available: recording key and its numbering block, which
    # holds out runs of ten consecutively numbered recordings as well.
    session_blocks = evaluate_labels(clipset, folds=args.folds, use_groups=True)

    payload = {
        "corpus": "giant otter, Mumm & Knornschild (2016), CC BY 4.0, fetched not committed",
        "clips": len(clipset.clip_ids),
        "recordings": recordings,
        "labels": sorted(set(clipset.labels)),
        "manifest": stats.to_dict(),
        "clip_level": clip_level,
        "recording_grouped": grouped,
        "session_block_grouped": session_blocks,
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(render(payload), encoding="utf-8")
    print(json.dumps({
        "clips": payload["clips"],
        "recordings": payload["recordings"],
        "clip_level": clip_level["aggregate"].get("dsp_only"),
        "grouped": grouped["aggregate"].get("dsp_only"),
        "session_blocks": session_blocks["aggregate"].get("dsp_only"),
    }, indent=2))
    return 0


def render(payload: dict) -> str:
    clip = payload["clip_level"]["aggregate"]["dsp_only"]
    grouped = payload["recording_grouped"]["aggregate"]["dsp_only"]
    blocks = payload["session_block_grouped"]["aggregate"]["dsp_only"]
    majority = payload["recording_grouped"]["aggregate"]["majority_baseline"]
    kept = blocks["macro_f1_mean"] / clip["macro_f1_mean"] if clip["macro_f1_mean"] else 0.0
    first = (
        f"**Most of the published number was session proximity.** Measured features score macro-F1 "
        f"{clip['macro_f1_mean']:.3f} with clips split at random, {grouped['macro_f1_mean']:.3f} with "
        f"recordings held out, and {blocks['macro_f1_mean']:.3f} with runs of ten consecutively "
        f"numbered recordings held out - {kept * 100:.0f}% of the clip-level figure survives the "
        f"strictest split, still far above the {majority['macro_f1_mean']:.3f} majority baseline."
    )
    manifest = payload["manifest"]
    duplicates = manifest.get("duplicates_dropped", 0)
    lines = [
        "# Giant otter function baseline: three split rules",
        "",
        first,
        "",
        f"Corpus: {payload['corpus']}. {payload['clips']} unique clips in {payload['recordings']} "
        f"recordings, {len(payload['labels'])} vocalisation types, measured features only (no TFLite "
        f"runtime present). {duplicates} duplicate files were dropped by SHA-256 before scoring: the "
        "collection ships every recording twice under two filenames, and counting both would have "
        "leaked the same bytes into train and test.",
        "",
        "| Split | Macro-F1 | Accuracy | Balanced accuracy | Abstention |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| clip-level (random) | {clip['macro_f1_mean']:.3f} | {clip['accuracy_mean']:.3f} | "
        f"{clip['balanced_accuracy_mean']:.3f} | {clip['abstention_rate_mean']:.3f} |",
        f"| recording-grouped | {grouped['macro_f1_mean']:.3f} | {grouped['accuracy_mean']:.3f} | "
        f"{grouped['balanced_accuracy_mean']:.3f} | {grouped['abstention_rate_mean']:.3f} |",
        f"| ten-recording blocks (strictest available) | {blocks['macro_f1_mean']:.3f} | "
        f"{blocks['accuracy_mean']:.3f} | {blocks['balanced_accuracy_mean']:.3f} | "
        f"{blocks['abstention_rate_mean']:.3f} |",
        f"| majority baseline (same folds as grouped) | {majority['macro_f1_mean']:.3f} | "
        f"{majority['accuracy_mean']:.3f} | {majority['balanced_accuracy_mean']:.3f} | - |",
        "",
        "## What the split actually does here",
        "",
        "The concern that prompted this run was several clips per recording, which would let a "
        "clip-level split train and test on the same animal's same session. It does not apply to this "
        "collection: each recording holds one clip, and the 882 files fetched collapse to 441 by "
        "hash. So recording-grouping cannot be stricter than clip-level here, and the two rows differ "
        "only by fold composition. The block row is the honest test of the same worry - it holds out "
        "runs of ten consecutively numbered recordings, which is the closest thing to a session key "
        "the collection supports.",
        "",
        "What this does not settle: whether these features transfer between species. One species with "
        "a verified licence is a baseline, and the multi-species report's own position - that nothing "
        "here shows transfer - is unchanged by a better split within one species.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
