from fastapi.testclient import TestClient
from sentimentapi.core import evaluate
from sentimentapi.app import app

def test_evaluate_runs():
    res = evaluate()
    assert 0.0 <= res["held_out_accuracy"] <= 1.0 and res["n_test"] == 12

def test_predict_positive():
    client = TestClient(app)
    r = client.post("/predict", json={"text": "I love this, it is excellent"})
    assert r.status_code == 200 and r.json()["label"] == "positive"

def test_predict_negative():
    client = TestClient(app)
    r = client.post("/predict", json={"text": "Terrible and awful, I hate it"})
    assert r.json()["label"] == "negative"
