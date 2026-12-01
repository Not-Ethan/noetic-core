# Noetic Core

Experiments in mapping language-model survey answers to response distributions, then examining how calibration changes agreement with human reference distributions.

![Calibration results](demo/preview.png)

[Watch the demo](demo/demo.mp4)

## Reproduce the saved-results summary

Python 3.10+; no API calls, model downloads, or third-party packages:

```sh
python3 demo/summarize.py
```

The included saved experiment has **11 evaluation-labeled questions**: mean normalized Wasserstein distance changes from **0.2871 to 0.1266**, with **9 improvements and 2 regressions**. The summary includes every evaluation row with finite before/after distances; calibration rows are excluded. Lower distance is better.

This is a small saved experiment, not a fresh held-out benchmark or a controlled comparison against published systems. The JSON retains all 11 rows and the checksum of the original diagnostics file. Raw survey responses and datasets are not redistributed here.

## Research code

- `generate_llm_outputs_opinionqa_anchors.py`: response generation and semantic-anchor mapping.
- `visualize_opinionqa_ssr.py`: scoring, calibration, and diagnostics.
- `run_opinionqa_pipeline.py`: experiment orchestration.
- `visualize_calibration_comparison.py`: plots all evaluation cases, including regressions.

To work with the research pipeline, install `requirements-research.txt` into a virtual environment, obtain the required survey data separately, and configure the JSON paths for your own run. Generation requires your own `OPENAI_API_KEY` and makes paid API calls; it is not needed for the demo. The original experiment's dataset and generated-response files are intentionally absent, so the research pipeline does not run out of the box with its default paths.

## Context and attribution

The project builds on semantic-similarity rating methodology and OpinionQA-style evaluation; it does not claim to originate those methods. The related SSR implementation and methodology are documented by [PyMC Labs](https://github.com/pymc-labs/semantic-similarity-rating). This public snapshot preserves the experiment code while separating it from the private working repository and its datasets.

The distance implementation averages absolute differences between cumulative distributions over the option count. Compare values only under matching definitions and evaluation conditions.
