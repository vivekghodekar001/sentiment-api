# sentiment-api

**A sentiment-analysis REST API — TF-IDF + logistic regression trained on a small bundled dataset, served with FastAPI.**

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
git clone <this-repo-url>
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
