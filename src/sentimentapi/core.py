from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Small bundled, hand-written demo dataset (not scraped data).
TEXTS = [
    "I love this product, it works great", "Excellent quality and fast delivery",
    "This is amazing, highly recommended", "Very happy with the purchase",
    "Great value for money, superb", "The service was wonderful and kind",
    "Fantastic experience from start to finish", "I am delighted with the results",
    "Perfect, exactly what I needed", "Brilliant design and easy to use",
    "Good quality and I am happy", "Works great and looks excellent",
    "I love the design, very good", "Happy with this great product",
    "Excellent service, I recommend it", "Wonderful quality, very happy",
    "Great purchase, works perfectly", "Amazing value, I love it",
    "Superb and easy, highly recommended", "Delighted, excellent in every way",
    "Terrible quality, broke immediately", "I hate this, worst purchase ever",
    "Awful service and rude staff", "Very disappointed, do not buy",
    "The product is useless and slow", "Horrible experience, waste of money",
    "Bad quality and late delivery", "I regret buying this junk",
    "Poor design, frustrating to use", "Dreadful, it stopped working",
    "Bad quality and I am unhappy", "Works poorly and looks awful",
    "I hate the design, very bad", "Unhappy with this terrible product",
    "Awful service, I do not recommend it", "Horrible quality, very unhappy",
    "Bad purchase, works badly", "Terrible value, I hate it",
    "Dreadful and hard, not recommended", "Disappointed, awful in every way",
]
LABELS = [1] * 20 + [0] * 20

def train_model():
    pipe = Pipeline([("tfidf", TfidfVectorizer()),
                     ("clf", LogisticRegression(max_iter=1000))])
    return pipe.fit(TEXTS, LABELS)

def evaluate():
    Xtr, Xte, ytr, yte = train_test_split(TEXTS, LABELS, test_size=0.3,
                                          random_state=1, stratify=LABELS)
    pipe = Pipeline([("tfidf", TfidfVectorizer()),
                     ("clf", LogisticRegression(max_iter=1000))]).fit(Xtr, ytr)
    return {"held_out_accuracy": round(float(accuracy_score(yte, pipe.predict(Xte))), 4),
            "n_train": len(ytr), "n_test": len(yte)}
