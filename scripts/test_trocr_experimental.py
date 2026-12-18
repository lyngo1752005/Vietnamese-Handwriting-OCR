
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import cv2

from src.recognition.trocr_experimental import (
    ExperimentalTrOCRRecognizer
)

image_path = "outputs/line_crops/line_1.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        "Khong tim thay anh: " + image_path
    )

recognizer = ExperimentalTrOCRRecognizer()

result = recognizer.recognize(image)

print("\nKet qua nhan dien:")
print(result)
