<table align="center"><tr><td><img src="assets/logo.webp" alt="sentiment-api logo" width="96"></td><td>

# sentiment-api

**Sentiment analysis as a clean REST API.**

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="sentiment-api banner" width="100%"></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/sentiment-api/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://sentiment-api-psi.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://sentiment-api-psi.vercel.app">https://sentiment-api-psi.vercel.app</a></p>

## Overview

A TF-IDF + logistic-regression sentiment classifier trained on 3,000 real review sentences and served as a FastAPI API. The exact trained model is exported to `model.json`, so the deployed API scores with the same weights that produced the reported metrics — no retraining at cold start.

## Highlights

- 5,000-feature TF-IDF (1–2 grams, sublinear) + logistic regression (C=10)
- Single and batch scoring with latency display
- Exported model artifact served verbatim by the API
- Input-first: score your own text, batch lines, or an uploaded .txt file
- Held-out accuracy 0.800 on real sentences

## Architecture

```mermaid
flowchart LR
  A[Review text] --> B[TF-IDF vectorizer]
  B --> C[Logistic regression]
  C --> D[Label + P(positive)]
  E[model.json artifact] --> B
```

## Dataset

| Field | Value |
| --- | --- |
| Name | UCI Sentiment Labelled Sentences |
| Source | https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences |
| Size | 3000 |
| Notes | Real labelled sentences from Amazon, IMDb, and Yelp reviews (1,000 each). |

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Held-out accuracy | 0.8 |
| F1 | 0.7978 |
| Test sentences | 750 |
| Confusion [[TN,FP],[FN,TP]] | [[304, 71], [79, 296]] |

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/sentiment-api.git
cd sentiment-api
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage

```bash
curl -X POST https://sentiment-api-psi.vercel.app/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"The battery life is amazing"}'
```

## Project structure

```text
sentiment-api/
├── src/sentimentapi/        # core logic (dataset loaders, models, evaluation)
├── scripts/run_demo.py    # end-to-end demo on the real dataset
├── tests/test_core.py     # offline unit tests (no network)
├── index.html             # live interactive demo
├── assets/                # logo + banner
└── Dockerfile             # containerized run
```

## Design

The live demo uses a **Claymorphism triage console with minimal editorial layout** interface: a compact tabbed app shell (tool first, results and methods one tap away) so the working tool fits the viewport with minimal scrolling.

## Limitations

Short review sentences only; sarcasm and domain shift degrade accuracy.

## Roadmap

- Expand automated tests around edge cases
- Add dataset versioning notes when upstream data changes
- Benchmark against one additional baseline

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
