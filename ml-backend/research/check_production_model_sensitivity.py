
import joblib
import pandas as pd

from train_model import extract_url_features

MODEL_PATH = (
    "training models/combined_group_experiment/"
    "selected_grouped_model.joblib"
)

# Load the exact model artifact used by Flask
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_names = artifact["feature_names"]

print("Model loaded:", type(model).__name__)
print("Feature count:", len(feature_names))

urls = [
    "https://www.google.com",
    "https://www.google.com/",
    "https://www.google.com/search?q=weather"
]

print("\n========== PRODUCTION MODEL TEST ==========\n")

for url in urls:
    features = extract_url_features(url)

    X = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    probabilities = model.predict_proba(X)[0]
    phishing_index = list(model.classes_).index(0)

    phishing_probability = probabilities[phishing_index] * 100

    print("URL:", url)
    print(f"Phishing probability: {phishing_probability:.2f}%")
    print("-" * 70)
