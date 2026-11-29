import json, sys
sys.path.insert(0, "src")
from sentimentapi.core import evaluate, train_model
m = train_model()
samples = {t: ("positive" if m.predict([t])[0] == 1 else "negative")
           for t in ["This is fantastic and I love it", "Awful, broke on day one"]}
print(json.dumps({"evaluation": evaluate(), "sample_predictions": samples}, indent=2))
