
import cv2
import glob
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.detection.skew_corrector import SkewCorrector

detector = SkewCorrector()

os.makedirs("outputs/skew_test", exist_ok=True)

files = sorted(
    glob.glob("outputs/line_crops/*.jpg"),
    key=lambda f: int(
        os.path.basename(f).split("_")[1].split(".")[0]
    )
)

for file in files[-5:]:
    image = cv2.imread(file)

    if image is None:
        continue

    corrected = detector.correct(image)

    name = os.path.basename(file)

    cv2.imwrite(
        "outputs/skew_test/before_" + name,
        image
    )

    cv2.imwrite(
        "outputs/skew_test/after_" + name,
        corrected
    )

    print("Da can chinh:", name)

print("Hoan thanh kiem tra!")
