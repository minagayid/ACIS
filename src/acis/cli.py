"""Command-line entry points for local validation, evaluation, and serving."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from acis.api.service import ACISStore, create_server
from acis.audio.features import acoustic_vector
from acis.config import ProjectConfig, load_config
from acis.dataset.loaders import join_training_examples
from acis.dataset.split import grouped_split
from acis.evaluation.metrics import evaluate_predictions
from acis.evaluation.reports import render_report, write_report
from acis.ingest.manifest import validate_dataset
from acis.models.baseline import ContextBaseline
from acis.models.inference import predict_with_evidence
from acis.models.loader import create_model, load_model_artifact


def _paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recordings", required=True, help="recording manifest JSONL")
    parser.add_argument("--annotations", required=True, help="annotation JSONL")
    parser.add_argument("--config", default="configs/dog_baseline.json", help="runtime JSON configuration")


def _is_synthetic(path: str) -> bool:
    normalized = Path(path).as_posix().rstrip("/")
    return normalized.startswith("data/examples/") or normalized.endswith("/data/examples") or "/data/examples/" in normalized


def _fingerprint(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _missing_features(example) -> bool:
    try:
        acoustic_vector(example.annotation)
    except ValueError:
        return True
    return False


def _artifact_metadata(config: ProjectConfig, recordings, annotations, training_examples, config_path: str, dataset_status: str) -> dict[str, Any]:
    return {
        "dataset_status": dataset_status,
        "dataset_fingerprint": _fingerprint({"recordings": [item.to_dict() for item in recordings], "annotations": [item.to_dict() for item in annotations]}),
        "config_fingerprint": _fingerprint(asdict(config)),
        "config_path": str(config_path),
        "training_segment_ids": [item.annotation.segment_id for item in training_examples],
        "training_animal_ids": sorted({item.animal_id for item in training_examples}),
        "training_species": sorted({item.species for item in training_examples}),
        "species_scope": list(config.species_scope),
    }


def _load(args: argparse.Namespace):
    config = load_config(args.config)
    if config.model not in {ContextBaseline.name, "species-routed-standardized-nearest-centroid"}:
        raise ValueError(f"unsupported configured model: {config.model}")
    recordings, annotations = validate_dataset(args.recordings, args.annotations)
    mismatched_species = sorted({item.species for item in recordings if item.species not in config.species_scope})
    if mismatched_species:
        raise ValueError(f"recordings contain species outside configured species scope {list(config.species_scope)}: {mismatched_species}")
    mismatched_labels = sorted({label for item in annotations for label in item.context_labels if label not in config.labels})
    if mismatched_labels:
        raise ValueError(f"annotations contain labels outside config: {mismatched_labels}")
    return config, recordings, annotations, join_training_examples(recordings, annotations)


def _metrics(model: ContextBaseline, examples, *, baseline_labels: list[str] | None = None):
    truth: list[str] = []
    predicted: list[str] = []
    probabilities: list[dict[str, float]] = []
    abstained: list[bool] = []
    animal_ids: list[str] = []
    excluded = {"unknown": 0, "multi_label": 0, "missing_acoustic_features": 0}
    for example in examples:
        if not example.is_single_label:
            excluded["multi_label"] += 1
            continue
        if example.target_label == "unknown":
            excluded["unknown"] += 1
            continue
        if _missing_features(example):
            excluded["missing_acoustic_features"] += 1
            continue
        result = predict_with_evidence(model, example.annotation, species=example.species, neighbors=None)
        truth.append(example.label)
        predicted.append(result.predicted_label if result.predicted_label is not None else "abstained")
        probabilities.append(result.probabilities)
        abstained.append(result.abstained)
        animal_ids.append(example.animal_id)
    metrics = evaluate_predictions(
        truth,
        predicted,
        probabilities,
        abstained=abstained,
        animal_ids=animal_ids,
        baseline_labels=baseline_labels,
    )
    metrics["excluded"] = excluded
    return metrics


def command_validate(args: argparse.Namespace) -> int:
    config, recordings, annotations, examples = _load(args)
    excluded = {
        "unknown": sum(item.target_label == "unknown" for item in examples if item.is_single_label),
        "multi_label": sum(not item.is_single_label for item in examples),
        "missing_acoustic_features": sum(
            1 for item in examples
            if item.is_single_label and item.target_label != "unknown" and _missing_features(item)
        ),
    }
    print(json.dumps({"valid": True, "config_species": config.species, "species_scope": list(config.species_scope), "recordings": len(recordings), "annotations": len(annotations), "excluded_from_single_label_baseline": excluded}, indent=2))
    return 0


def command_train(args: argparse.Namespace) -> int:
    config, recordings, annotations, examples = _load(args)
    if _is_synthetic(args.recordings) and not args.allow_synthetic:
        raise SystemExit("refusing to train from the synthetic fixture without --allow-synthetic")
    model = create_model(config.model, abstention_threshold=config.abstention_threshold).fit(examples, allow_excluded=args.allow_exclusions)
    model.artifact_metadata = _artifact_metadata(config, recordings, annotations, model.training_examples, args.config, "synthetic_fixture" if _is_synthetic(args.recordings) else "empirical")
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(model.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(destination), "labels": model.labels, "dataset_status": model.artifact_metadata["dataset_status"]}, indent=2))
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    config, recordings, annotations, examples = _load(args)
    if _is_synthetic(args.recordings) and not args.allow_synthetic:
        raise SystemExit("refusing to evaluate the synthetic fixture without --allow-synthetic")
    split = grouped_split(examples)
    model = create_model(config.model, abstention_threshold=config.abstention_threshold).fit(split.train, allow_excluded=args.allow_exclusions)
    metrics = {
        "validation": _metrics(model, split.validation, baseline_labels=[item.label for item in split.train]),
        "test": _metrics(model, split.test, baseline_labels=[item.label for item in split.train]),
    }
    split_payload = {
        "train_animals": list(split.train_animals),
        "validation_animals": list(split.validation_animals),
        "test_animals": list(split.test_animals),
        "train_segments": [item.annotation.segment_id for item in split.train],
        "validation_segments": [item.annotation.segment_id for item in split.validation],
        "test_segments": [item.annotation.segment_id for item in split.test],
    }
    report_metrics = metrics["test"]
    report = render_report(
        metrics=report_metrics,
        split=split_payload,
        model=model.to_dict(),
        dataset_status="synthetic_fixture" if _is_synthetic(args.recordings) else "empirical",
        dataset_note=(
            f"{len(recordings)} recordings and {len(annotations)} annotations. "
            "The split is grouped by animal; this fixture is a contract/demo corpus, not evidence of real-world performance."
        ),
    )
    write_report(args.output, report)
    if args.metrics_output:
        metrics_path = Path(args.metrics_output)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps({"dataset_status": "synthetic_fixture" if _is_synthetic(args.recordings) else "empirical", "metrics": metrics, "split": split_payload, "model": model.to_dict()}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": args.output, "metrics_output": args.metrics_output, "dataset_status": "synthetic_fixture" if _is_synthetic(args.recordings) else "empirical", "validation": metrics["validation"], "test": metrics["test"]}, indent=2))
    return 0


def command_serve(args: argparse.Namespace) -> int:
    config, recordings, annotations, examples = _load(args)
    store = ACISStore()
    for recording in recordings:
        store.add_recording(recording)
    for annotation in annotations:
        store.add_annotation(annotation)
    if args.model:
        artifact = json.loads(Path(args.model).read_text(encoding="utf-8"))
        expected_config = _fingerprint(asdict(config))
        artifact_config = artifact.get("metadata", {}).get("config_fingerprint")
        if artifact_config and artifact_config != expected_config:
            raise ValueError("model artifact configuration does not match --config")
        store.model = load_model_artifact(artifact)
        store.inference_mode = "artifact"
        store.dataset_status = str(artifact.get("metadata", {}).get("dataset_status", "unknown"))
    else:
        if not args.allow_synthetic and _is_synthetic(args.recordings):
            raise SystemExit("refusing to serve the synthetic fixture without --allow-synthetic")
        store.model = create_model(config.model, abstention_threshold=config.abstention_threshold).fit(examples, allow_excluded=args.allow_exclusions)
        store.inference_mode = "in_sample_demo"
        store.dataset_status = "synthetic_fixture" if _is_synthetic(args.recordings) else "empirical"
    store.training_segment_ids = set(item.annotation.segment_id for item in store.model.training_examples)
    store.training_segment_ids.update(store.model.artifact_metadata.get("training_segment_ids", []))
    if args.evaluation:
        store.evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    server = create_server(store, host=args.host, port=args.port, allow_unsafe_host=args.allow_unsafe_host)
    if args.allow_unsafe_host and args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: unauthenticated ACIS API is exposed beyond loopback; do not use on an untrusted network.", flush=True)
    print(f"ACIS Context Lab listening on http://{args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0



def command_encode_eval(args: argparse.Namespace) -> int:
    """Does a pretrained encoder beat a bag of symbols on the same folds?"""

    import collections

    from acis.evaluation import sequence_encoder as seq

    units = seq.load_units(args.metadata, task=args.task)
    by_dog: dict[str, list] = collections.defaultdict(list)
    for unit in units:
        by_dog[unit.dog].append(unit)
    balanced = [unit for dog in sorted(by_dog) for unit in by_dog[dog][: args.per_dog]]
    print(f"{len(balanced)} units from {len(by_dog)} dogs, {args.folds} whole-dog folds", flush=True)
    report = seq.compare(balanced, folds=args.folds, epochs=args.epochs)
    seq.write(args.output, args.metrics, report)
    print(seq.render(report))
    return 0


def command_measure(args: argparse.Namespace) -> int:
    """Measure real audio with the same feature definitions the models use."""

    from acis.audio.dsp import FEATURE_SET_VERSION, measure_features
    from acis.audio.wav import read_wav

    path = Path(args.audio)
    clip = read_wav(path, target_rate_hz=args.sample_rate)
    features = measure_features(clip.samples, clip.sample_rate_hz)
    payload: dict[str, Any] = {
        "audio": str(path),
        "duration_ms": clip.duration_ms,
        "sample_rate_hz": clip.sample_rate_hz,
        "feature_set_version": FEATURE_SET_VERSION,
        "features": features,
    }
    if args.model:
        from acis.audio.embedding import YamNetEmbedder

        embedder = YamNetEmbedder(args.model, args.labels)
        result = embedder.embed(clip.samples, clip.sample_rate_hz)
        payload["embedding_model"] = result.model_name
        payload["embedding_dimension"] = len(result.embedding)
        payload["audioset_top_classes"] = result.top_classes(args.top_k)
    print(json.dumps(payload, indent=2))
    return 0


def command_extract(args: argparse.Namespace) -> int:
    from acis.audio.embedding import YamNetEmbedder
    from acis.dataset.canine import build_manifest, read_manifest
    from acis.features.extract import extract_corpus

    if args.build_manifest:
        summary = build_manifest(
            args.metadata,
            args.manifest,
            dog_range=tuple(args.dog_range) if args.dog_range else None,
            limit=args.manifest_limit,
        )
        print(json.dumps({"manifest": summary}, indent=2), flush=True)
    units = read_manifest(args.manifest)
    embedder = None
    if args.model:
        embedder = YamNetEmbedder(args.model, args.labels)
    stats = extract_corpus(
        units,
        args.audio_root,
        args.features_dir,
        embedder=embedder,
        limit=args.limit,
    )
    print(json.dumps(stats, indent=2))
    return 0


def command_eval_canine(args: argparse.Namespace) -> int:
    from acis.dataset.canine import DATASET_CITATION, DATASET_ID, DATASET_LICENSE
    from acis.evaluation.real_audio import (
        evaluate_age_regression,
        evaluate_classification,
        evaluate_identity_control,
        evaluate_longitudinal_age,
        load_corpus,
        render_real_report,
        write_json,
    )

    dataset = load_corpus(args.manifest, args.features_dir)
    classification = evaluate_classification(
        dataset,
        task=args.task,
        folds=args.folds,
        epochs=args.epochs,
        abstention_threshold=args.abstention_threshold,
    )
    regression = evaluate_age_regression(dataset, folds=args.folds)
    identity = evaluate_identity_control(dataset)
    longitudinal = evaluate_longitudinal_age(dataset)
    payload = {
        "corpus": {
            "dataset_id": DATASET_ID,
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "units": len(dataset.segment_ids),
            "dogs": len({unit.dog_id for unit in dataset.units}),
            "dogs_with_audio": len({unit.dog_id for unit in dataset.units}),
            "embedding_model": dataset.embedding_model,
            "feature_set_version": "measured-audio-v1",
        },
        "classification": classification,
        "regression": regression,
        "identity_control": identity,
        "longitudinal": longitudinal,
    }
    write_json(args.metrics_output, payload)
    report = render_real_report(payload)
    write_report(args.output, report)
    print(json.dumps({
        "report": args.output,
        "metrics": args.metrics_output,
        "units": len(dataset.segment_ids),
        "aggregate": classification["aggregate"],
        "regression": {key: regression[key] for key in ("mae_months_mean", "baseline_mae_months_mean", "spearman_mean")},
        "identity_control": {key: identity[key] for key in ("top1_accuracy", "top5_accuracy", "chance_top1", "chance_top5")},
        "longitudinal": {key: longitudinal.get(key) for key in ("dogs_scored", "pooled_spearman", "pooled_mae_months", "median_dog_spearman")},
    }, indent=2))
    return 0


def command_lm(args: argparse.Namespace) -> int:
    from acis.dataset.canine import read_manifest
    from acis.nlp.evaluate import evaluate_style_identification, evaluate_transcript_lm, render_lm_report

    units = read_manifest(args.manifest)
    transformer = None
    if args.transformer:
        transformer = {
            "epochs": args.transformer_epochs,
            "context": args.transformer_context,
            "embedding_dim": args.transformer_dim,
            "layers": args.transformer_layers,
            "heads": args.transformer_heads,
            "batch_size": args.transformer_batch_size,
        }
    payload = evaluate_transcript_lm(
        units,
        folds=args.folds,
        order=args.order,
        epochs=args.epochs,
        long_order=args.long_order,
        transformer=transformer,
    )
    style = evaluate_style_identification(units, folds=args.folds, order=2) if args.style else None
    write_report(args.output, render_lm_report(payload, style))
    Path(args.metrics_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_output).write_text(
        json.dumps({"language_model": payload, "style_identification": style}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"report": args.output, "metrics": args.metrics_output, "aggregate": payload["aggregate"], "vocabulary": payload["vocabulary"]}, indent=2))
    return 0



def command_eval_multispecies(args: argparse.Namespace) -> int:
    from acis.audio.embedding import YamNetEmbedder
    from acis.evaluation.multispecies import embed_manifest, evaluate_labels, render_report

    from acis.evaluation.multispecies import build_augmented_pool

    embedder = None if args.features_only else YamNetEmbedder(args.model, args.labels)
    clipset = embed_manifest(
        args.manifest,
        args.audio_root,
        embedder,
        dedupe_near_duplicates=args.near_duplicates,
    )
    pool = None
    if args.augment_copies:
        pool = build_augmented_pool(clipset, embedder, copies=args.augment_copies, seed=99)
    payload = evaluate_labels(
        clipset,
        folds=args.folds,
        epochs=args.epochs,
        abstention_threshold=args.abstention_threshold,
        use_groups=args.group_disjoint,
        augment_copies=args.augment_copies,
        embedder=embedder,
        pool=pool,
    )
    comparison = None
    if args.compare_splits and args.group_disjoint:
        clip_level = evaluate_labels(clipset, folds=args.folds, epochs=args.epochs, abstention_threshold=args.abstention_threshold)
        strict = evaluate_labels(
            clipset, folds=args.folds, epochs=args.epochs,
            abstention_threshold=args.abstention_threshold, use_groups=True,
        )
        comparison = {
            name: {
                "clip_level": clip_level["aggregate"][name]["macro_f1_mean"],
                "group_disjoint": strict["aggregate"][name]["macro_f1_mean"],
                "group_disjoint_augmented": payload["aggregate"][name]["macro_f1_mean"],
            }
            for name in payload["aggregate"]
        }
        payload["clip_level_reference"] = clip_level["aggregate"]
        payload["group_disjoint_reference"] = strict["aggregate"]
        payload["comparison"] = comparison
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(render_report(payload, comparison), encoding="utf-8")
    Path(args.metrics_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_output).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": args.output,
        "metrics": args.metrics_output,
        "clips": payload["clips"],
        "labels": len(payload["labels"]),
        "aggregate": payload["aggregate"],
        "shuffled_label_control": payload["shuffled_label_control"],
    }, indent=2))
    return 0


def command_eval_bat_sequences(args: argparse.Namespace) -> int:
    from acis.evaluation.bat_sequences import analyse, render_report

    payload = analyse(
        args.subset,
        args.audio_root,
        symbols=args.symbols,
        folds=args.folds,
        order=args.order,
        bigram_min_count=args.bigram_min_count,
        l2=args.l2,
    )
    # Only aggregates are written: the corpus is CC BY-ND, so per-clip derived
    # sequences must not leave the machine.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(render_report(payload), encoding="utf-8")
    Path(args.metrics_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_output).write_text(
        json.dumps({key: value for key, value in payload.items() if key != "per_clip"}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "report": args.output,
        "metrics": args.metrics_output,
        "clips": payload["clips"],
        "emitters": payload["emitters"],
        "language_model": {key: value for key, value in payload["language_model"].items() if key != "per_fold"},
        "emitter_prediction": {key: value for key, value in payload["emitter_prediction"].items() if key != "per_fold"},
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ACIS Context Lab local research tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate recording and annotation JSONL")
    _paths(validate)
    validate.set_defaults(handler=command_validate)

    train = subparsers.add_parser("train", help="fit and serialize the transparent baseline")
    _paths(train)
    train.add_argument("--output", default="evaluations/baseline-model.json")
    train.add_argument("--allow-synthetic", action="store_true")
    train.add_argument("--allow-exclusions", action="store_true", help="explicitly skip multi-label and unknown annotations")
    train.set_defaults(handler=command_train)

    evaluate = subparsers.add_parser("evaluate", help="run grouped validation/test evaluation")
    _paths(evaluate)
    evaluate.add_argument("--output", default="evaluations/example-report.md")
    evaluate.add_argument("--metrics-output", default="evaluations/example-metrics.json")
    evaluate.add_argument("--allow-synthetic", action="store_true")
    evaluate.add_argument("--allow-exclusions", action="store_true", help="explicitly skip multi-label and unknown annotations")
    evaluate.set_defaults(handler=command_evaluate)

    serve = subparsers.add_parser("serve", help="serve the local JSON API")
    _paths(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--model", help="serialized model artifact; without it, service runs in in-sample demo mode")
    serve.add_argument("--evaluation", help="machine-readable evaluation JSON to expose at /v1/evaluations/latest")
    serve.add_argument("--allow-synthetic", action="store_true")
    serve.add_argument("--allow-exclusions", action="store_true", help="explicitly skip multi-label and unknown annotations")
    serve.add_argument("--allow-unsafe-host", action="store_true", help="allow binding beyond loopback; unauthenticated")
    serve.set_defaults(handler=command_serve)

    encode = subparsers.add_parser(
        "encode-eval", help="compare a pretrained encoder against order-blind baselines on bark-unit sequences")
    encode.add_argument("--metadata", required=True, help="barkunit_metadata.tsv from the canine corpus")
    encode.add_argument("--task", default="age_group", choices=["age_group", "breed"])
    encode.add_argument("--per-dog", type=int, default=60, help="cap units per dog so no animal dominates")
    encode.add_argument("--folds", type=int, default=5)
    encode.add_argument("--epochs", type=int, default=120)
    encode.add_argument("--output", default="evaluations/sequence-encoder-report.md")
    encode.add_argument("--metrics", default="evaluations/sequence-encoder-metrics.json")
    encode.set_defaults(handler=command_encode_eval)

    measure = subparsers.add_parser("measure", help="measure acoustic features from a real WAV file")
    measure.add_argument("--audio", required=True, help="path to a WAV file")
    measure.add_argument("--sample-rate", type=int, default=16000)
    measure.add_argument("--model", help="optional YAMNet tflite model for embeddings")
    measure.add_argument("--labels", help="YAMNet label map (JSON)")
    measure.add_argument("--top-k", type=int, default=5)
    measure.set_defaults(handler=command_measure)

    extract = subparsers.add_parser("extract", help="measure features and embeddings for a corpus")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--audio-root", required=True)
    extract.add_argument("--features-dir", required=True)
    extract.add_argument("--model")
    extract.add_argument("--labels")
    extract.add_argument("--limit", type=int)
    extract.add_argument("--build-manifest", action="store_true", help="rebuild the manifest from the dataset metadata table")
    extract.add_argument("--metadata")
    extract.add_argument("--dog-range", nargs=2, type=int, metavar=("LOW", "HIGH"))
    extract.add_argument("--manifest-limit", type=int)
    extract.set_defaults(handler=command_extract)

    eval_canine = subparsers.add_parser("eval-canine", help="dog-disjoint evaluation on the real canine corpus")
    eval_canine.add_argument("--manifest", required=True)
    eval_canine.add_argument("--features-dir", required=True)
    eval_canine.add_argument("--output", default="evaluations/real-report.md")
    eval_canine.add_argument("--metrics-output", default="evaluations/real-metrics.json")
    eval_canine.add_argument("--task", default="age_group", choices=["age_group", "breed", "sequence_position"])
    eval_canine.add_argument("--folds", type=int, default=5)
    eval_canine.add_argument("--epochs", type=int, default=150)
    eval_canine.add_argument("--abstention-threshold", type=float, default=0.6)
    eval_canine.set_defaults(handler=command_eval_canine)

    lm = subparsers.add_parser("lm", help="language models over bark-unit transcripts")
    lm.add_argument("--manifest", required=True)
    lm.add_argument("--output", default="evaluations/language-model-report.md")
    lm.add_argument("--metrics-output", default="evaluations/language-model-metrics.json")
    lm.add_argument("--folds", type=int, default=5)
    lm.add_argument("--order", type=int, default=3)
    lm.add_argument("--epochs", type=int, default=30)
    lm.add_argument("--long-order", type=int, default=5, help="longest count-based n-gram to fit; 0 disables it")
    lm.add_argument("--transformer", action="store_true", help="also fit the transformer language model (needs torch)")
    lm.add_argument("--transformer-epochs", type=int, default=3)
    lm.add_argument("--transformer-context", type=int, default=64)
    lm.add_argument("--transformer-dim", type=int, default=128)
    lm.add_argument("--transformer-layers", type=int, default=2)
    lm.add_argument("--transformer-heads", type=int, default=4)
    lm.add_argument("--transformer-batch-size", type=int, default=64)
    lm.add_argument("--no-style", dest="style", action="store_false", help="skip the closed-set identity test")
    lm.set_defaults(style=True)
    lm.set_defaults(handler=command_lm)

    multi = subparsers.add_parser("eval-multispecies", help="labelled baseline on the multi-species manifest")
    multi.add_argument("--manifest", required=True)
    multi.add_argument("--audio-root", required=True)
    multi.add_argument("--model", help="YAMNet .tflite; omit with --features-only")
    multi.add_argument("--labels", help="YAMNet label file; omit with --features-only")
    multi.add_argument("--features-only", action="store_true", help="score measured features alone, no TFLite runtime needed")
    multi.add_argument("--output", default="evaluations/multispecies-report.md")
    multi.add_argument("--metrics-output", default="evaluations/multispecies-metrics.json")
    multi.add_argument("--folds", type=int, default=5)
    multi.add_argument("--epochs", type=int, default=120)
    multi.add_argument("--abstention-threshold", type=float, default=0.6)
    multi.add_argument("--group-disjoint", action="store_true", help="fold by duplicate cluster and pseudo-session, not by clip")
    multi.add_argument("--near-duplicates", action="store_true", help="cluster near-duplicate clips from log-mel fingerprints")
    multi.add_argument("--augment-copies", type=int, default=0, help="augmented copies of each training clip")
    multi.add_argument("--compare-splits", action="store_true", help="also run clip-level and unaugmented group-disjoint references")
    multi.set_defaults(handler=command_eval_multispecies)

    bats = subparsers.add_parser("eval-bat-sequences", help="syllable sequences from bat calls as language")
    bats.add_argument("--subset", required=True, help="subset.json written by scripts/fetch_bats.py")
    bats.add_argument("--audio-root", required=True)
    bats.add_argument("--output", default="evaluations/bat-sequences-report.md")
    bats.add_argument("--metrics-output", default="evaluations/bat-sequences-metrics.json")
    bats.add_argument("--symbols", type=int, default=8)
    bats.add_argument("--folds", type=int, default=5)
    bats.add_argument("--order", type=int, default=2)
    bats.add_argument("--bigram-min-count", type=int, default=5)
    bats.add_argument("--l2", type=float, default=1e-2)
    bats.set_defaults(handler=command_eval_bat_sequences)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
