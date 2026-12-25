# The context model on real bark segments

Corpus: ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset, CC BY-NC-SA 4.0, fetched not committed. 263 segments from 25 dogs, posted to `POST /v1/audio` with the WAV in the request body, so every number below came from samples the service measured, not from an annotation file.

## What this is, and what it is not

The model behind these predictions was fitted on a 16-segment fixture; every response carries `trained_on: synthetic_fixture` and the claim text the service attaches to it. These clips carry no labels for play, separation, alert, food or resting, so **this is not an accuracy result**. It answers a narrower question: does the documented route measure real audio and predict from that measurement, and what does the model say when it is shown animals it was never built from.

## What came back

| Measure | Value |
| --- | ---: |
| segments | 263 |
| dogs | 25 |
| abstained | 244 (92.8%) |
| mean confidence | 0.5195 |
| median distance to nearest centroid | 5.249 |
| median latency per clip | 3 ms |

| Prediction | Segments |
| --- | ---: |
| (abstained) | 244 (92.8%) |
| food_context | 10 (3.8%) |
| separation_context | 6 (2.3%) |
| alert_context | 3 (1.1%) |

Abstention reasons: low_confidence 34, out_of_distribution_heuristic 210.

## How to read it

The useful part is not which label won. It is that real segments, recorded on other equipment in other rooms, sit far from centroids learned on a fixture and the service says so instead of guessing: the abstention rate and the centroid distances are the honest signal that this model does not know these animals. A high confidence here would have been the worrying result.

The limit stays where it was. The model is a contract demonstration until a corpus with these operational labels and usable terms exists; the one real candidate (Yin & McCowan 2004, 693 recordings, aggression/play/contact) states no terms on its distribution pages, so it is not used, and that is recorded in `docs/licence-audit.md` rather than worked around.
