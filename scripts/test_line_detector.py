
import sys
import os

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import cv2

from src.detection.opencv_line_detector import OpenCVLineDetector

# Đường dẫn ảnh đầu vào
IMAGE_PATH = "data/raw/1.jpg"

# Thư mục lưu ảnh từng dòng
OUTPUT_DIR = "outputs/line_crops"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Đọc ảnh
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Không tìm thấy ảnh: " + IMAGE_PATH)

# Khởi tạo bộ tách dòng
detector = OpenCVLineDetector()

# Phát hiện và cắt dòng
lines = detector.detect(image)

print("So dong phat hien:", len(lines))

# Lưu từng dòng
for index, line in enumerate(lines):
    output_path = os.path.join(
        OUTPUT_DIR,
        "line_" + str(index + 1) + ".jpg"
    )

    cv2.imwrite(output_path, line)

    print("Da luu:", output_path)

print("Hoan thanh kiem thu tach dong!")
