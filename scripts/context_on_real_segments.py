"""Run the context model on real bark segments, over the service's own HTTP route.

The six-label context model is fitted on a 16-segment fixture, because no public
corpus carries those operational labels under terms this project can verify.
That limit stays. What this script answers is the other half of the question:
does the documented route actually measure real audio and predict from the
measurement, or does it only work on the fixture it was built from?

So it posts real segments from the canine corpus (CC BY-NC-SA 4.0, fetched not
committed) to ``POST /v1/audio`` and records what comes back. There is no ground
truth for these labels on these clips, so nothing here is an accuracy number. It
is a report on the pipeline: what it predicted, how often it abstained, how far
the clips sat from the training centroids, and how long a clip took.

    python -m acis.cli serve --model data/models/dog-baseline.json --allow-synthetic --port 8099 &
    python scripts/context_on_real_segments.py \
        --manifest /tmp/canine/manifest.jsonl --audio-root /tmp/canine/audio \
        --service http://127.0.0.1:8099 --per-dog 12 \
        --output evaluations/context-real-segments.md \
        --metrics evaluations/context-real-segments-metrics.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path


def post(url: str, body: bytes, *, content_type: str = "application/json") -> dict:
    request = urllib.request.Request(url, data=body, headers={"Content-Type": content_type})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def register_recording(service: str, dog_id: str, index: int) -> None:
    payload = {
        "recording_id": f"canine-{dog_id}",
        "animal_id": dog_id,
        "species": "Canis lupus familiaris",
        "file_uri": f"canine/{dog_id}",
        "captured_at": "2024-01-01T00:00:00Z",
        "session_id": f"canine-session-{index}",
        "site_id": "canine-corpus",
        "device_id": "unknown",
        "location_class": "unspecified",
        "consent_status": "documented",
        "wild_or_domestic": "domestic",
    }
    try:
        post(f"{service}/v1/recordings", json.dumps(payload).encode())
    except urllib.error.HTTPError as exc:  # already registered is fine
        if exc.code != 400:
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio-root", required=True)
    parser.add_argument("--service", default="http://127.0.0.1:8099")
    parser.add_argument("--per-dog", type=int, default=12, help="clips sampled per dog, spread across the dog's clips")
    parser.add_argument("--output", default="evaluations/context-real-segments.md")
    parser.add_argument("--metrics", default="evaluations/context-real-segments-metrics.json")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    by_dog: dict[str, list[dict]] = {}
    for row in rows:
        by_dog.setdefault(str(row["dog_id"]), []).append(row)

    health = json.loads(urllib.request.urlopen(f"{args.service}/health", timeout=30).read())
    root = Path(args.audio_root)

    sampled: list[dict] = []
    for index, (dog, dog_rows) in enumerate(sorted(by_dog.items())):
        dog_rows.sort(key=lambda row: row["segment_id"])
        step = max(1, len(dog_rows) // args.per_dog)
        chosen = dog_rows[::step][: args.per_dog]
        register_recording(args.service, dog, index)
        sampled.extend(chosen)

    results: list[dict] = []
    latencies: list[float] = []
    for row in sampled:
        path = root / str(row["audio_path"])
        if not path.exists():
            continue
        started = time.monotonic()
        answer = post(
            f"{args.service}/v1/audio?recording_id=canine-{row['dog_id']}",
            path.read_bytes(),
            content_type="audio/wav",
        )
        elapsed = time.monotonic() - started
        latencies.append(elapsed)
        prediction = answer.get("prediction", {})
        results.append(
            {
                "segment_id": row["segment_id"],
                "dog_id": row["dog_id"],
                "duration_ms": answer.get("duration_ms"),
                "feature_source": answer.get("feature_source"),
                "trained_on": prediction.get("trained_on"),
                "context_claim": prediction.get("context_claim"),
                "predicted_label": prediction.get("predicted_label"),
                "confidence": prediction.get("predictive_confidence"),
                "abstained": prediction.get("abstained"),
                "abstention_reason": prediction.get("abstention_reason"),
                "min_centroid_distance": (prediction.get("evidence") or {}).get("min_centroid_distance"),
                "ood_flags": prediction.get("ood_flags"),
                "probabilities": prediction.get("probabilities"),
                "latency_ms": round(elapsed * 1000),
            }
        )

    labels = Counter(item["predicted_label"] or "(abstained)" for item in results)
    abstained = sum(1 for item in results if item["abstained"])
    confidences = [item["confidence"] for item in results if item["confidence"] is not None]
    distances = [item["min_centroid_distance"] for item in results if item["min_centroid_distance"] is not None]
    probabilities = Counter()
    for item in results:
        for label, value in (item["probabilities"] or {}).items():
            probabilities[label] += value

    payload = {
        "service": args.service,
        "health": health,
        "clips": len(results),
        "dogs": len({item["dog_id"] for item in results}),
        "corpus": "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed",
        "trained_on": sorted({str(item["trained_on"]) for item in results}),
        "labels": dict(labels),
        "abstained": abstained,
        "abstention_rate": round(abstained / len(results), 4) if results else 0.0,
        "abstention_reasons": dict(Counter(item["abstention_reason"] for item in results if item["abstention_reason"])),
        "mean_confidence": round(statistics.fmean(confidences), 4) if confidences else None,
        "median_min_centroid_distance": round(statistics.median(distances), 3) if distances else None,
        "mean_latency_ms": round(statistics.fmean(latencies) * 1000) if latencies else None,
        "median_latency_ms": round(statistics.median(latencies) * 1000) if latencies else None,
        "mean_probability_mass": {label: round(value / len(results), 4) for label, value in sorted(probabilities.items())} if results else {},
        "examples": results[:5],
    }

    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    report = render(payload)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(report, encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("clips", "dogs", "labels", "abstention_rate", "mean_confidence", "median_min_centroid_distance", "median_latency_ms")}, indent=2))
    return 0


def render(payload: dict) -> str:
    labels = payload["labels"]
    total = payload["clips"] or 1
    lines = [
        "# The context model on real bark segments",
        "",
        f"Corpus: {payload['corpus']}. {payload['clips']} segments from {payload['dogs']} dogs, "
        "posted to `POST /v1/audio` with the WAV in the request body, so every number below came "
        "from samples the service measured, not from an annotation file.",
        "",
        "## What this is, and what it is not",
        "",
        "The model behind these predictions was fitted on a 16-segment fixture; every response "
        f"carries `trained_on: {', '.join(payload['trained_on'])}` and the claim text the service "
        "attaches to it. These clips carry no labels for play, separation, alert, food or resting, "
        "so **this is not an accuracy result**. It answers a narrower question: does the documented "
        "route measure real audio and predict from that measurement, and what does the model say "
        "when it is shown animals it was never built from.",
        "",
        "## What came back",
        "",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| segments | {payload['clips']} |",
        f"| dogs | {payload['dogs']} |",
        f"| abstained | {payload['abstained']} ({payload['abstention_rate'] * 100:.1f}%) |",
        f"| mean confidence | {payload['mean_confidence']} |",
        f"| median distance to nearest centroid | {payload['median_min_centroid_distance']} |",
        f"| median latency per clip | {payload['median_latency_ms']} ms |",
        "",
        "| Prediction | Segments |",
        "| --- | ---: |",
    ]
    for label, count in sorted(labels.items(), key=lambda item: -item[1]):
        lines.append(f"| {label} | {count} ({count / total * 100:.1f}%) |")
    lines += [
        "",
        "Abstention reasons: "
        + (", ".join(f"{name} {count}" for name, count in payload["abstention_reasons"].items()) or "none")
        + ".",
        "",
        "## How to read it",
        "",
        "The useful part is not which label won. It is that real segments, recorded on other "
        "equipment in other rooms, sit far from centroids learned on a fixture and the service says "
        "so instead of guessing: the abstention rate and the centroid distances are the honest "
        "signal that this model does not know these animals. A high confidence here would have been "
        "the worrying result.",
        "",
        "The limit stays where it was. The model is a contract demonstration until a corpus with "
        "these operational labels and usable terms exists; the one real candidate (Yin & McCowan "
        "2004, 693 recordings, aggression/play/contact) states no terms on its distribution pages, "
        "so it is not used, and that is recorded in `docs/licence-audit.md` rather than worked "
        "around.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
