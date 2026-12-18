
import sys
import os
import cv2
import numpy as np

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

IMAGE_PATH = "data/raw/1.jpg"

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Khong tim thay anh")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

binary = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    15
)

height, width = gray.shape

kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (max(20, width // 25), 1)
)

horizontal_lines = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel
)

text_binary = cv2.subtract(binary, horizontal_lines)

projection = np.sum(text_binary > 0, axis=1)

print("Kich thuoc anh:", width, "x", height)

for threshold_test in [100, 110, 120, 130]:
    active_rows = projection >= threshold_test

    regions = []
    start = None

    for i, active in enumerate(active_rows):
        if active and start is None:
            start = i

        elif not active and start is not None:
            regions.append((start, i))
            start = None

    if start is not None:
        regions.append((start, height))

    print("\nNguong:", threshold_test)
    print("So vung:", len(regions))

    for j, (y1, y2) in enumerate(regions):
        print(
            "Vung", j + 1,
            ":", y1, "-", y2,
            "Chieu cao:", y2 - y1
        )

os.makedirs("outputs/debug", exist_ok=True)

cv2.imwrite(
    "outputs/debug/removed_lines.jpg",
    text_binary
)

print("\nDa hoan thanh debug!")
