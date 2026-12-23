# Local API contract

The server binds to loopback by default and has no authentication. Do not expose it to an untrusted network. Responses redact raw file URIs, collector IDs, animal IDs, device IDs, and session/site identifiers.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, inference mode, and claim policy. |
| `POST` | `/v1/recordings` | Register a manifest entry. |
| `POST` | `/v1/annotations` | Add one annotation segment. |
| `POST` | `/v1/recordings/{recording_id}/segments` | Add one segment with the path supplying `recording_id`. |
| `POST` | `/v1/audio` | Measure a WAV from the request body and, optionally, predict from that measurement. |
| `POST` | `/v1/predict` | Return an uncalibrated baseline score, abstention, and retrievable evidence. |
| `GET` | `/v1/examples/{segment_id}` | Return a redacted example for local review. |
| `GET` | `/v1/evaluations/latest` | Return an evaluation artifact loaded at startup, if provided. |

## Audio request

`POST /v1/audio` takes a RIFF/WAVE file as the raw request body (up to 8 MB) and
measures it with `acis.audio`, the same code path the corpus runs use. Nothing is
read from an annotation file, so the numbers in the response are the ones in the
samples you sent.

```bash
curl -X POST --data-binary @clip.wav http://127.0.0.1:8080/v1/audio
```

The response carries `feature_source: "measured"`, `feature_set_version`, the
audio's SHA-256, the duration and sample rate, and the full feature set (the
canonical six plus the wider descriptive set: spectral shape, pitch, harmonicity
and band energies).

Add `?recording_id=` with a recording already registered in the service and the
route also predicts: it builds the segment from the measurement, then runs the
same `predict_with_evidence` path as `/v1/predict`, returning `prediction` next to
`features`. A real recording that does not resemble the loaded corpus comes back
abstained (`out_of_distribution_heuristic`) rather than labelled, which is the
intended behaviour.

This route needs the audio extra (`python -m pip install -e ".[audio]"`). Without
it the service still starts and serves every other endpoint, `/health` reports
`audio_route: "unavailable"`, and this route answers `503` with the install
command instead of failing obscurely.

## Prediction request

Register a recording and annotation first, then query by segment ID:

```json
{"segment_id": "seg_0001"}
```

The response contains `confidence_kind: "uncalibrated_model_score"`. `predicted_label` is `null` when the model abstains; inspect `abstention_reason` and `ood_flags`. A result is an association hypothesis, not an animal-language translation.

The service reports `inference_mode: "in_sample_demo"` when it fits on the loaded fixture corpus. That mode is for API contract testing only and must not be treated as held-out evaluation. Artifact mode is selected with `--model`.
