
import joblib
import pandas as pd

from train_model import extract_url_features

# Load baseline model
baseline = joblib.load(
    "training models/combined_group_experiment/"
    "selected_validation_model.joblib"
)

# Load experimental model
experimental_data = joblib.load(
    "training models/bias_investigation/"
    "model_without_https.joblib"
)

experimental = experimental_data["model"]

# Feature names
all_features = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "subdomain_count",
    "is_https",
    "is_ip_address",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "at_symbol_count",
    "hyphen_count",
    "dot_count",
    "slash_count",
    "question_mark_count",
    "equals_count",
    "ampersand_count",
    "percent_encoding_count",
    "has_punycode",
    "has_suspicious_term",
    "hostname_has_double_dot",
    "hostname_has_hyphen",
    "https_token_in_hostname"
]

experimental_features = [
    feature for feature in all_features
    if feature != "is_https"
]

# Diagnostic URLs - not a security certification
test_urls = [
    "https://www.google.com/",
    "https://www.google.com/search?q=weather",
    "https://www.google.com/search?client=opera-gx&q=google+weather&sourceid=opera&ie=UTF-8&oe=UTF-8",
    "https://www.bing.com/search?q=weather",
    "https://duckduckgo.com/?q=weather",
    "https://en.wikipedia.org/w/index.php?search=weather",
    "https://www.youtube.com/results?search_query=music",
    "https://github.com/search?q=python&type=repositories",
    "https://support.google.com/chrome/answer/95414",
    "https://www.google.com/maps/search/restaurants"
]

print("\n========== SEARCH URL MODEL COMPARISON ==========\n")

for url in test_urls:

    features = extract_url_features(url)

    X_all = pd.DataFrame(
        [[features[name] for name in all_features]],
        columns=all_features
    )

    X_without_https = pd.DataFrame(
        [[features[name] for name in experimental_features]],
        columns=experimental_features
    )

    baseline_probability = baseline.predict_proba(X_all)[
        0, list(baseline.classes_).index(0)
    ]

    experimental_probability = experimental.predict_proba(
        X_without_https
    )[0, list(experimental.classes_).index(0)]

    print("URL:", url)
    print(f"Model A phishing probability: {baseline_probability * 100:.2f}%")
    print(f"Model B phishing probability: {experimental_probability * 100:.2f}%")
    print("-" * 90)
