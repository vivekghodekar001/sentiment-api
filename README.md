<p align="center"><img src="assets/banner.png" alt="sentiment-api banner" width="100%"></p>

<h1 align="center">sentiment-api</h1>
<p align="center"><b>A sentiment-analysis REST API — TF-IDF + logistic regression trained on a small bundled dataset, served with FastAPI.</b></p>

<p align="center">
  <a href="https://github.com/vivekghodekar001/sentiment-api/actions/workflows/ci.yml"><img src="https://github.com/vivekghodekar001/sentiment-api/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <a href="https://sentiment-api-psi.vercel.app"><img src="https://img.shields.io/badge/demo-live-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <b>Live demo:</b> <a href="https://sentiment-api-psi.vercel.app">https://sentiment-api-psi.vercel.app</a></p>

## Features
- scikit-learn pipeline: TF-IDF vectorizer + logistic regression
- `POST /predict` returns label and positive-class probability; `GET /health` for liveness
- Held-out evaluation script with an honest small-data accuracy
- Bundled hand-written demo dataset (40 short reviews, balanced)

## Architecture
```text
bundled texts ─► TF-IDF ─► logistic regression ─► trained pipeline
request text ─► pipeline.predict_proba ─► {"label", "positive_probability"}
```

## Quickstart
```bash
git clone https://github.com/vivekghodekar001/sentiment-api.git
cd sentiment-api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```
Run the API:
```bash
PYTHONPATH=src uvicorn sentimentapi.app:app --port 8000
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "I love this, it is excellent"}'
```

## API
| Endpoint | Description |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` |
| `POST /predict` | Body: `{"text": "..."}`; returns `label` and `positive_probability` |

## Results (measured)
Held-out split of the bundled 40-text dataset (28 train / 12 test, seed 1):

| Metric | Value |
|---|---:|
| Held-out accuracy | 0.6667 |
| Sample: "This is fantastic and I love it" | positive |
| Sample: "Awful, broke on day one" | negative |

Tests: 3 passed.

## Limitations
- The bundled dataset is tiny and hand-written; 0.6667 held-out accuracy reflects that, not production quality
- Binary sentiment only; no neutral class, sarcasm, or multilingual support
- Model retrains at startup from the bundled data

## Roadmap
- Larger public dataset option (e.g., IMDB) with the same pipeline
- Neutral class and probability calibration
- Model persistence + versioned loading

## Tech stack
Python, scikit-learn, FastAPI, Uvicorn, pytest. MIT license.

---

<p align="right"><sub>Demo project · synthetic/bundled data · metrics measured from local runs</sub></p>
