
import joblib
import pandas as pd

from train_model import extract_url_features

# Load the saved QuishShield model
artifact = joblib.load("quishshield_model.joblib")
model = artifact["model"]
feature_names = artifact["feature_names"]

# URLs to investigate
test_urls = [
    "https://www.wikipedia.org",
    "https://www.google.com",
    "https://www.google.com/search?q=weather",
    "https://www.amazon.com",
    "https://www.amazon.com/s?k=books",
    "https://example.org/about#contact",
]

print("\n========== QUISHSHIELD FEATURE DIAGNOSTICS ==========\n")

for url in test_urls:
    features = extract_url_features(url)

    # Keep the exact feature order used during training
    row = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)

    phishing_index = classes.index(0)
    phishing_probability = probabilities[phishing_index] * 100

    prediction = model.predict(row)[0]

    print("\nURL:", url)
    print("Prediction:", "Phishing" if prediction == 0 else "Legitimate")
    print(f"Phishing probability: {phishing_probability:.2f}%")
    print("Extracted features:")

    for name, value in features.items():
        print(f"  {name}: {value}")

# Show the most influential Random Forest features
classifier = model.named_steps["classifier"]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": classifier.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n========== TOP 10 IMPORTANT FEATURES ==========\n")
print(importance.head(10).to_string(index=False))

print("\n========== DIAGNOSTICS FINISHED ==========")
