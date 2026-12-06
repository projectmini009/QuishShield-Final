
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from train_model import extract_url_features

URL = "https://www.youtube.com/shorts/78FQt1Lk-eA"

DATA_PATH = BACKEND_DIR / "combined_group_split.csv"

MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
features = artifact["feature_names"]

df = pd.read_csv(DATA_PATH)

matches = df[
    (df["URL"] == URL)
    & (df["split"] == "validation")
].copy()

print("\nYOUTUBE URL PREDICTION INVESTIGATION")
print("=" * 60)
print("Matching validation rows:", len(matches))

if len(matches) == 0:
    raise ValueError("URL not found in validation partition.")

for row_number, (_, row) in enumerate(matches.iterrows(), start=1):

    stored = pd.DataFrame(
        [row[features].to_dict()],
        columns=features
    ).apply(pd.to_numeric, errors="coerce")

    extracted_dict = extract_url_features(URL)

    extracted = pd.DataFrame(
        [extracted_dict],
        columns=features
    ).apply(pd.to_numeric, errors="coerce")

    stored_values = stored.to_numpy(dtype=float)
    extracted_values = extracted.to_numpy(dtype=float)

    print(f"\nMATCH {row_number}")
    print("Source:", row["source"])
    print("Actual label:", row["label"])

    print("\nFEATURE COMPARISON")
    print("Exactly equal:", np.array_equal(
        stored_values,
        extracted_values,
        equal_nan=True
    ))

    differences = []

    for feature in features:
        a = stored.iloc[0][feature]
        b = extracted.iloc[0][feature]

        if not (
            (pd.isna(a) and pd.isna(b))
            or a == b
        ):
            differences.append((feature, a, b))

    print("Different features:", differences)

    print("\nALL FEATURE VALUES")
    for feature in features:
        print(
            f"{feature:30s}",
            "stored =", stored.iloc[0][feature],
            "| extracted =", extracted.iloc[0][feature]
        )

    class_zero_index = list(model.classes_).index(0)

    stored_probability_1 = model.predict_proba(
        stored
    )[0, class_zero_index]

    stored_probability_2 = model.predict_proba(
        stored
    )[0, class_zero_index]

    extracted_probability = model.predict_proba(
        extracted
    )[0, class_zero_index]

    print("\nPREDICTIONS")
    print("Stored probability, first run:", stored_probability_1)
    print("Stored probability, second run:", stored_probability_2)
    print("Extracted probability:", extracted_probability)

    print(
        "Stored repeated prediction identical:",
        stored_probability_1 == stored_probability_2
    )
