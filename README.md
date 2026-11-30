<p align="center"><img src="assets/banner.png" alt="sentiment-api banner" width="100%"></p>

<h1 align="center">sentiment-api</h1>

<p align="center"><strong>Sentiment analysis as a clean REST API.</strong></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/sentiment-api/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://sentiment-api-psi.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://sentiment-api-psi.vercel.app">https://sentiment-api-psi.vercel.app</a></p>

sentiment-api is a TF-IDF + logistic-regression sentiment classifier trained on 3,000 real labelled sentences from Amazon, IMDb, and Yelp reviews (UCI Sentiment Labelled Sentences). The trained model is exported to `model.json` and served by FastAPI with single and batch scoring.

## Dataset

**UCI Sentiment Labelled Sentences** — Real labelled sentences from Amazon, IMDb, and Yelp reviews (1,000 each). Source: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Held-out accuracy | 0.784 |
| Held-out F1 | 0.7817 |
| Test sentences | 750 |
| Confusion matrix | [[298, 77], [85, 290]] |

## Features

- TF-IDF (1–2 grams) + logistic regression
- Exported model artifact served without retraining
- Single + batch scoring with CSV export
- Token-contribution explanations in the web tool

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/sentiment-api.git
cd sentiment-api
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Limitations

Short review sentences only; sarcasm and domain shift (e.g. finance text) will degrade accuracy.

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
