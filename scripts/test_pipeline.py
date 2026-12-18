
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import run_pipeline


# Bo nhan dien gia de kiem tra pipeline
class FakeRecognizer:
    def __init__(self):
        self.count = 0

    def recognize(self, line_image):
        self.count += 1
        return "Dong thu " + str(self.count)


recognizer = FakeRecognizer()

result = run_pipeline(
    "data/raw/1.jpg",
    recognizer
)

print("So dong nhan dien:", len(result.line_texts))
print("So lan goi recognizer:", recognizer.count)

print("\nVan ban Faithful OCR:")
print(result.faithful_text)
