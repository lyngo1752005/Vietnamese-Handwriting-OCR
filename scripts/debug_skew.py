
import cv2
import glob
import os
import numpy as np

files = sorted(
    glob.glob("outputs/line_crops/*.jpg"),
    key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0])
)

print("Goc nghieng cua 5 dong cuoi:")

for file in files[-5:]:
    image = cv2.imread(file)

    if image is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Nhi phan hoa
    _, binary = cv2.threshold(
        gray, 180, 255, cv2.THRESH_BINARY_INV
    )

    # Loai bo duong ke ngang
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (40, 1)
    )

    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    text = cv2.subtract(binary, horizontal)

    # Lay toa do cac diem chu
    points = cv2.findNonZero(text)

    if points is None or len(points) < 10:
        print(os.path.basename(file), "-> Khong du du lieu")
        continue

    # Hoi quy duong thang qua cac diem chu
    points = points.reshape(-1, 2)

    vx, vy, x0, y0 = cv2.fitLine(
        points.astype(np.float32),
        cv2.DIST_L2,
        0, 0.01, 0.01
    )

    angle = np.degrees(np.arctan2(vy[0], vx[0]))


    # Tao anh minh hoa duong hoi quy
    debug = cv2.cvtColor(text, cv2.COLOR_GRAY2BGR)

    h, w = text.shape

    x1 = int(x0[0] - vx[0] * w)
    y1 = int(y0[0] - vy[0] * w)
    x2 = int(x0[0] + vx[0] * w)
    y2 = int(y0[0] + vy[0] * w)

    cv2.line(
        debug,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        1
    )

    output = "outputs/debug/" + os.path.basename(file)
    os.makedirs("outputs/debug", exist_ok=True)
    cv2.imwrite(output, debug)

    print(
        os.path.basename(file),
        "-> Goc:",
        round(float(angle), 2),
        "do"
    )
