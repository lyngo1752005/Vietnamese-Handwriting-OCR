
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import cv2

from src.detection.opencv_line_detector import OpenCVLineDetector
from src.recognition.trocr_experimental import (
    ExperimentalTrOCRRecognizer
)

# Doc anh goc
image = cv2.imread("data/raw/1.jpg")

if image is None:
    raise FileNotFoundError("Khong tim thay data/raw/1.jpg")

# Tach dong
detector = OpenCVLineDetector()
line_crops = detector.detect(image)

print("Tong so dong:", len(line_crops))

# Khoi tao TrOCR mot lan
recognizer = ExperimentalTrOCRRecognizer()

# Nhan dien 3 dong dau tien
for i in range(min(3, len(line_crops))):
    print("\nDang nhan dien dong", i + 1)

    result = recognizer.recognize(line_crops[i])

    print("Ket qua:", result)

print("\nDa kiem tra xong!")
