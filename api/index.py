import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sentimentapi.app import app

@app.get("/")
def root():
    return {"service": "sentiment-api", "description": "Sentiment analysis API: TF-IDF + logistic regression served with FastAPI.",
            "docs": "/docs", "health": "/health"}
