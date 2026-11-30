"""Sentiment classification trained on the real UCI Sentiment Labelled Sentences dataset.

The deployed model is exported to model.json (TF-IDF vocabulary, IDF weights,
logistic-regression coefficients) so the API serves the exact trained model
without retraining at cold start.
"""
import io, json, re, urllib.request, zipfile
from pathlib import Path
import numpy as np

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip"
MODEL_PATH = Path(__file__).with_name("model.json")

def load_dataset():
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()))
    texts, labels = [], []
    for name in z.namelist():
        if name.endswith("_labelled.txt") and "__MACOSX" not in name:
            for line in z.read(name).decode("utf-8", "ignore").splitlines():
                if "\t" in line:
                    t, lab = line.rsplit("\t", 1)
                    if lab.strip() in ("0", "1"): texts.append(t.strip()); labels.append(int(lab))
    return texts, labels

def train_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    texts, labels = load_dataset()
    return make_pipeline(TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(max_iter=1000, C=10)).fit(texts, labels)

class ExportedModel:
    """Reimplements the trained TF-IDF + logistic regression from model.json."""
    def __init__(self, path=MODEL_PATH):
        m = json.loads(Path(path).read_text())
        self.vocab, self.idf = m["vocab"], np.array(m["idf"])
        self.coef, self.intercept = np.array(m["coef"]), float(m["intercept"])
        self.sublinear = bool(m.get("sublinear", False))
    def _features(self, text):
        tokens = re.findall(r"\b\w\w+\b", text.lower())
        grams = tokens + [tokens[i] + " " + tokens[i + 1] for i in range(len(tokens) - 1)]
        x = np.zeros(len(self.idf))
        for g in grams:
            if g in self.vocab: x[self.vocab[g]] += 1
        if self.sublinear:
            nz = x > 0
            x[nz] = 1 + np.log(x[nz])
        x = x * self.idf
        n = np.linalg.norm(x)
        return x / n if n else x
    def predict_proba_one(self, text):
        z = float(self._features(text) @ self.coef + self.intercept)
        return 1 / (1 + np.exp(-z))
    def predict(self, text):
        p = self.predict_proba_one(text)
        return ("positive" if p >= 0.5 else "negative"), round(float(p), 4)

def load_model():
    return ExportedModel()
