.PHONY: test compile validate evaluate

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

compile:
	python -m compileall -q src

validate:
	PYTHONPATH=src python -m acis.cli validate --recordings data/examples/recordings.jsonl --annotations data/examples/annotations.jsonl

evaluate:
	PYTHONPATH=src python -m acis.cli evaluate --recordings data/examples/recordings.jsonl --annotations data/examples/annotations.jsonl --output evaluations/example-report.md --allow-synthetic

# Real-audio track. Data and model files are fetched, never committed.
fetch-models:
	python scripts/fetch_models.py --output-dir data/models/yamnet

measure:
	PYTHONPATH=src python -m acis.cli measure --audio $(AUDIO) --model data/models/yamnet/yamnet.tflite --labels data/models/yamnet/labels.txt

extract:
	PYTHONPATH=src python -m acis.cli extract --manifest data/canine/manifest.jsonl --audio-root data/canine/audio --features-dir data/canine/features --model data/models/yamnet/yamnet.tflite --labels data/models/yamnet/labels.txt

eval-real:
	PYTHONPATH=src python -m acis.cli eval-canine --manifest data/canine/manifest.jsonl --features-dir data/canine/features

lm:
	PYTHONPATH=src python -m acis.cli lm --manifest data/canine/manifest.jsonl
