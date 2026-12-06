
import itertools
import joblib
import pandas as pd

from train_model import extract_url_features

MODEL_PATH = (
    "training models/combined_group_experiment/"
    "selected_grouped_model.joblib"
)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_names = artifact["feature_names"]

url_without_slash = "https://www.google.com"
url_with_slash = "https://www.google.com/"

base = extract_url_features(url_without_slash)
changed = extract_url_features(url_with_slash)

changed_features = [
    name for name in feature_names
    if base[name] != changed[name]
]

print("Changed features:", changed_features)

print("\n========== INDIVIDUAL FEATURE TESTS ==========\n")

def predict(features):
    X = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names
    )

    probabilities = model.predict_proba(X)[0]
    phishing_index = list(model.classes_).index(0)

    return probabilities[phishing_index] * 100

print("Original probability:", round(predict(base), 4), "%")

for feature in changed_features:
    test_features = base.copy()
    test_features[feature] = changed[feature]

    print(
        feature,
        "->",
        changed[feature],
        "| Probability:",
        round(predict(test_features), 4),
        "%"
    )

print("\n========== FEATURE COMBINATION TESTS ==========\n")

for count in range(1, len(changed_features) + 1):
    for combination in itertools.combinations(changed_features, count):

        test_features = base.copy()

        for feature in combination:
            test_features[feature] = changed[feature]

        probability = predict(test_features)

        print(
            ", ".join(combination),
            "|",
            round(probability, 4),
            "%"
        )

print("\nActual trailing-slash probability:", round(predict(changed), 4), "%")
