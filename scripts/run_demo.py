from sentimentapi.core import load_model

if __name__ == "__main__":
    m = load_model()
    for t in ["I love this product, excellent quality", "Awful, broke immediately"]:
        print(t, "->", m.predict(t))
