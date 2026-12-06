
import sys
from pathlib import Path

# Locate the main ml-backend directory.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Add it to Python's import search path.
sys.path.insert(0, str(BACKEND_DIR))

# Import the original production feature extractor.
from train_model import extract_url_features


urls = [
    "https://example.com",
    "https://example.com/",
]

features = [extract_url_features(url) for url in urls]

print("\nQUISHSHIELD — URL FEATURE COMPARISON")
print("=" * 80)

print(f"{'Feature':<30} {'Without /':>18} {'With /':>18}")
print("-" * 80)

changed_count = 0

for name in features[0]:
    first = features[0][name]
    second = features[1][name]

    marker = ""

    if first != second:
        changed_count += 1
        marker = "  <-- CHANGED"

    print(
        f"{name:<30} "
        f"{str(first):>18} "
        f"{str(second):>18}{marker}"
    )

print("-" * 80)
print(f"Total features: {len(features[0])}")
print(f"Changed features: {changed_count}")
print(f"Unchanged features: {len(features[0]) - changed_count}")

print("\nDiagnostic only. No production files were modified.")
