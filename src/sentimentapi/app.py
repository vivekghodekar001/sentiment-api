from fastapi import FastAPI
from pydantic import BaseModel
from sentimentapi.core import train_model

app = FastAPI(title="sentiment-api")
model = train_model()

class PredictRequest(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    proba = float(model.predict_proba([req.text])[0][1])
    return {"label": "positive" if proba >= 0.5 else "negative",
            "positive_probability": round(proba, 4)}
