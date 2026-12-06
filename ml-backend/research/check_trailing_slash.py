
from train_model import extract_url_features

urls = [
    "https://www.google.com",
    "https://www.google.com/"
]

results = []

for url in urls:
    features = extract_url_features(url)
    results.append(features)

    print("\nURL:", url)
    print("Extracted features:")

    for name, value in features.items():
        print(f"{name}: {value}")

print("\n========== FEATURE DIFFERENCES ==========")

for name in results[0]:
    first = results[0][name]
    second = results[1][name]

    if first != second:
        print(f"{name}: {first} -> {second}")
