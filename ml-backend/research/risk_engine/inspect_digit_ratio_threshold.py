
from pathlib import Path
import joblib
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BACKEND_DIR
    / "training models"
    / "combined_group_experiment"
    / "selected_grouped_model.joblib"
)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]

features = artifact["feature_names"]
feature_index = features.index("digit_ratio")

classifier = model.named_steps["classifier"]

stored_value = 0.0714285714285714
extracted_value = 0.07142857142857142

print("\nDIGIT RATIO SPLIT THRESHOLD INVESTIGATION")
print("=" * 60)

print("Feature index:", feature_index)
print("Stored value:", repr(stored_value))
print("Extracted value:", repr(extracted_value))
print("Difference:", extracted_value - stored_value)

# Inspect histogram bin thresholds
bin_thresholds = classifier._bin_mapper.bin_thresholds_[
    feature_index
]

print("\nNEARBY BIN THRESHOLDS")

nearby = [
    float(t)
    for t in bin_thresholds
    if abs(float(t) - stored_value) < 1e-10
    or abs(float(t) - extracted_value) < 1e-10
]

if nearby:
    for threshold in nearby:
        print(repr(threshold))
else:
    print("No nearby bin thresholds found.")

# Inspect actual tree split thresholds
print("\nNEARBY TREE SPLIT THRESHOLDS")

found = []

for iteration, predictors in enumerate(classifier._predictors):

    for tree_number, predictor in enumerate(predictors):

        nodes = predictor.nodes

        for node_number, node in enumerate(nodes):

            if int(node["feature_idx"]) != feature_index:
                continue

            threshold = float(node["num_threshold"])

            if (
                abs(threshold - stored_value) < 1e-10
                or abs(threshold - extracted_value) < 1e-10
            ):
                found.append({
                    "iteration": iteration,
                    "tree": tree_number,
                    "node": node_number,
                    "threshold": threshold,
                    "stored_goes_left": stored_value <= threshold,
                    "extracted_goes_left": extracted_value <= threshold,
                })

if found:
    for item in found:
        print(item)
else:
    print("No nearby tree thresholds found.")

print("\nTotal nearby tree splits:", len(found))
print("Production model unchanged.")
