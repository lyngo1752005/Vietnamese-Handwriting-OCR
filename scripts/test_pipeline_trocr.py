
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import run_pipeline
from src.recognition.trocr_experimental import (
    ExperimentalTrOCRRecognizer
)

# Khoi tao TrOCR
recognizer = ExperimentalTrOCRRecognizer()

# Chay pipeline
start_time = time.time()

result = run_pipeline(
    "data/raw/1.jpg",
    recognizer
)

end_time = time.time()

# Hien thi ket qua
print("\n========== KET QUA PIPELINE ==========")

print("So dong nhan dien:", len(result.line_texts))

print("\nVan ban Faithful OCR:")
print(result.faithful_text)

print("\nThoi gian xu ly: {:.2f} giay".format(
    end_time - start_time
))

# Luu ket qua
output_path = ROOT_DIR / "outputs" / "faithful_ocr_experimental.txt"

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    file.write(result.faithful_text)

print("\nDa luu ket qua tai:", output_path)
