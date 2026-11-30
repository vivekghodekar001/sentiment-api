from sentimentapi.core import load_model
from sentimentapi.app import app
from fastapi.testclient import TestClient

model = load_model()

def test_positive_text():
    label, p = model.predict("I love this, it is excellent and wonderful")
    assert label == "positive" and p > 0.5

def test_negative_text():
    label, p = model.predict("Terrible, awful quality, I hate it")
    assert label == "negative" and p < 0.5

def test_api_predict():
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/predict", json={"text": "Great product, very happy with it"})
    assert r.status_code == 200 and r.json()["label"] == "positive"
