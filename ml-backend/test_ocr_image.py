"""Manual OCR check (requires EasyOCR). Not part of the automated suite.

    python test_ocr_image.py path/to/poster.png
"""
import json
import sys
from pathlib import Path

from research.risk_engine.quishshield_ocr_context import OCRContextAnalyzer

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
    sys.exit("Usage: python test_ocr_image.py path/to/image.png")

result = OCRContextAnalyzer().analyze_image_bytes(Path(sys.argv[1]).read_bytes())
print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
