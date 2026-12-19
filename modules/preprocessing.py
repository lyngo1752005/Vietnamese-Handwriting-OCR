"""
preprocessing.py
----------------
Các hàm tiền xử lý ảnh được trích từ notebook T03_T04hoàn_chỉnh.ipynb:

- deskew_image(image): chỉnh nghiêng ảnh.
- denoise_image(image): khử nhiễu ảnh màu.
- tien_xu_ly_anh(duong_dan_anh): đọc ảnh từ đường dẫn, chuyển xám,
  khử nhiễu và tăng tương phản bằng CLAHE.

Lưu ý:
- deskew_image() và denoise_image() nhận ảnh dạng NumPy array BGR
  (đọc bằng cv2.imread).
- tien_xu_ly_anh() nhận đường dẫn ảnh và trả về 2 ảnh dạng grayscale:
  (anh_xam, anh_tang_tuong_phan).
- Các hàm được giữ theo cách xử lý trong notebook gốc; cần kiểm thử trên
  ảnh thực tế trước khi bật mặc định trong pipeline website.
"""

import os
import tempfile

import cv2
import numpy as np

_mo_hinh_dinh_huong = None


def tai_mo_hinh_dinh_huong(device="cpu"):
    """Tải bộ phân loại hướng tài liệu một lần rồi dùng lại."""
    global _mo_hinh_dinh_huong
    if _mo_hinh_dinh_huong is None:
        from paddleocr import DocImgOrientationClassification

        _mo_hinh_dinh_huong = DocImgOrientationClassification(
            model_name="PP-LCNet_x1_0_doc_ori",
            device=device,
            enable_mkldnn=False,
        )
    return _mo_hinh_dinh_huong


def _tach_orientation_result(item):
    raw = getattr(item, "json", None)
    if callable(raw):
        raw = raw()
    if isinstance(raw, str):
        import json
        raw = json.loads(raw)
    if isinstance(raw, dict) and "res" in raw:
        raw = raw["res"]
    if not isinstance(raw, dict):
        raw = item if isinstance(item, dict) else {}

    labels = raw.get("label_names", getattr(item, "label_names", None))
    scores = raw.get("scores", getattr(item, "scores", None))
    if labels is None or len(labels) == 0:
        return 0, 0.0
    return int(labels[0]), float(scores[0]) if scores is not None and len(scores) else 1.0


def xoay_anh_theo_goc(image, angle):
    """Xoay ảnh theo góc CCW do bộ phân loại PaddleOCR trả về."""
    angle = int(angle) % 360
    rotations = {
        90: cv2.ROTATE_90_COUNTERCLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_CLOCKWISE,
    }
    code = rotations.get(angle)
    return cv2.rotate(image, code) if code is not None else image.copy()


def auto_orient_image(image, min_confidence=0.75, model=None):
    """Tự xoay tài liệu 90°/180°/270°; trả ảnh gốc nếu phân loại gặp lỗi."""
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    temp_path = None
    try:
        classifier = model if model is not None else tai_mo_hinh_dinh_huong()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            temp_path = temp_file.name
        if not cv2.imwrite(temp_path, image):
            return image.copy(), 0

        results = list(classifier.predict(input=temp_path))
        if not results:
            return image.copy(), 0
        angle, score = _tach_orientation_result(results[0])
        if angle in (90, 180, 270) and score >= min_confidence:
            return xoay_anh_theo_goc(image, angle), angle
        return image.copy(), 0
    except Exception as exc:
        print(f"[WARNING] Auto orientation skipped: {exc}")
        return image.copy(), 0
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def deskew_image(image, max_angle=12.0):
    """
    Chỉnh độ nghiêng nhỏ của dòng chữ mà không xoay nhầm ảnh ngang/dọc.

    Sử dụng adaptive threshold + nối ngang (morphological close) + lọc các
    contour thuôn dài giống dòng chữ để tính góc nghiêng trung vị.
    """
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return image.copy()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    max_area = 0.25 * (h * w)
    angles = []
    weights = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 80 or area > max_area:
            continue

        (_, _), (rw, rh), raw_angle = cv2.minAreaRect(cnt)
        if rw < 1 or rh < 1:
            continue

        aspect = max(rw, rh) / max(min(rw, rh), 1e-5)
        if aspect < 1.8:
            continue

        skew = (raw_angle - 90.0) if rw < rh else raw_angle
        if skew > 45.0:
            skew -= 90.0
        elif skew < -45.0:
            skew += 90.0

        if abs(skew) <= max_angle:
            angles.append(skew)
            weights.append(area)

    if not angles:
        return image.copy()

    order = np.argsort(angles)
    sorted_angles = np.asarray(angles, dtype=np.float64)[order]
    sorted_weights = np.asarray(weights, dtype=np.float64)[order]
    cum_weights = np.cumsum(sorted_weights)
    median_angle = float(
        sorted_angles[np.searchsorted(cum_weights, 0.5 * cum_weights[-1])]
    )

    if abs(median_angle) < 0.5 or abs(median_angle) > max_angle:
        return image.copy()

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)

    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return rotated


def denoise_image(image):
    """
    Khử nhiễu nhẹ bằng bilateral filter nhanh, giữ biên nét chữ.

    Tham số:
        image: Ảnh BGR dạng NumPy array.

    Trả về:
        Ảnh màu sau khi khử nhiễu.
    """
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    if image.ndim == 2:
        return cv2.medianBlur(image, 3)
    return cv2.bilateralFilter(image, d=5, sigmaColor=30, sigmaSpace=30)


def tien_xu_ly_anh(duong_dan_anh):
    """
    Chuyển ảnh sang grayscale, khử nhiễu nhẹ và tăng tương phản bằng CLAHE.

    Tham số:
        duong_dan_anh: Đường dẫn tới file ảnh.

    Trả về:
        Tuple (anh_xam, anh_tang_tuong_phan):
        - anh_xam: ảnh grayscale trước khi khử nhiễu.
        - anh_tang_tuong_phan: ảnh grayscale sau khử nhiễu và CLAHE.

    Lưu ý:
        Hàm này giữ nguyên kích thước ảnh, không thực hiện deskew.
    """
    # Đọc ảnh
    anh = cv2.imread(str(duong_dan_anh))

    if anh is None:
        raise ValueError(f"Không đọc được ảnh: {duong_dan_anh}")

    # Chuyển sang ảnh xám
    anh_xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)

    # Median 3x3 chạy nhanh hơn NLM, giảm nhiễu lấm tấm và giữ nét chữ.
    anh_khu_nhieu = cv2.medianBlur(anh_xam, 3)

    # Tăng tương phản bằng CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    anh_tang_tuong_phan = clahe.apply(anh_khu_nhieu)

    return anh_xam, anh_tang_tuong_phan
