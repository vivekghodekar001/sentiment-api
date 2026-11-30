from fastapi import FastAPI
from pydantic import BaseModel
from sentimentapi.core import load_model

app = FastAPI(title="sentiment-api")
model = load_model()

class PredictRequest(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    label, proba = model.predict(req.text)
    return {"label": label, "positive_probability": proba}
