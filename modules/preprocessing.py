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
    """Khởi tạo mô hình phân loại hướng tài liệu PP-LCNet_x1_0_doc_ori một lần và tái sử dụng."""
    global _mo_hinh_dinh_huong
    if _mo_hinh_dinh_huong is None:
        from paddleocr import DocImgOrientationClassification

        _mo_hinh_dinh_huong = DocImgOrientationClassification(
            model_name="PP-LCNet_x1_0_doc_ori",
            device=device,
            enable_mkldnn=False,
        )
    return _mo_hinh_dinh_huong


def xoay_anh_theo_goc(image, angle):
    """
    Xoay ảnh không mất dữ liệu theo quy ước ngược chiều kim đồng hồ (CCW) của PaddleX.

    - 90  -> xoay ngược chiều kim đồng hồ 90°
    - 180 -> xoay 180°
    - 270 -> xoay thuận chiều kim đồng hồ 90°
    - 0   -> giữ nguyên
    """
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    normalized = int(round(angle)) % 360
    if normalized == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if normalized == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image.copy()


def _tach_orientation_result(phan_tu):
    """Trích xuất (label_name, score) top-1 từ kết quả DocImgOrientationClassification."""
    raw = getattr(phan_tu, "json", None)
    if callable(raw):
        raw = raw()
    if isinstance(raw, str):
        import json

        raw = json.loads(raw)
    if isinstance(raw, dict) and "res" in raw:
        raw = raw["res"]
    if not isinstance(raw, dict):
        raw = phan_tu if isinstance(phan_tu, dict) else {}

    labels = raw.get("label_names", getattr(phan_tu, "label_names", None))
    scores = raw.get("scores", getattr(phan_tu, "scores", None))

    if labels is None or len(labels) == 0:
        return 0, 0.0

    angle = int(labels[0])
    score = float(scores[0]) if scores is not None and len(scores) > 0 else 1.0
    return angle, score


def auto_orient_image(image, min_confidence=0.75, model=None):
    """
    Tự động phát hiện và xoay ảnh tài liệu về đúng chiều đứng của chữ (0/90/180/270°).

    Tham số:
        image: Ảnh BGR dạng NumPy array.
        min_confidence: Ngưỡng độ tin cậy tối thiểu để áp dụng xoay.
        model: Mô hình tùy chọn (dùng cho unit test / tái sử dụng).

    Trả về:
        Tuple (anh_da_xoay, goc_da_xoay_ccw). Nếu lỗi hoặc dưới ngưỡng, trả về (image.copy(), 0).
    """
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    tmp_path = None
    try:
        classifier = model if model is not None else tai_mo_hinh_dinh_huong()

        tep = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_path = tep.name
        tep.close()
        cv2.imwrite(tmp_path, image)

        ket_qua = list(classifier.predict(input=tmp_path))
        if not ket_qua:
            return image.copy(), 0

        angle, score = _tach_orientation_result(ket_qua[0])
        if angle in (90, 180, 270) and score >= min_confidence:
            return xoay_anh_theo_goc(image, angle), angle
        return image.copy(), 0
    except Exception as exc:
        print(f"[WARNING] auto_orient_image skipped due to error: {exc}")
        return image.copy(), 0
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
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

    # Nhị phân hóa cục bộ giúp ít nhạy với bóng đổ/ngón tay/mép bàn hơn Otsu toàn ảnh
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )

    # Nối các ký tự trên cùng một dòng ngang thành dải liên tục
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

        # Chuẩn hóa góc của cạnh dài so với trục ngang (tương thích OpenCV 4.5+)
        skew = (raw_angle - 90.0) if rw < rh else raw_angle
        if skew > 45.0:
            skew -= 90.0
        elif skew < -45.0:
            skew += 90.0

        # Bỏ qua các vùng dọc đứng (ví dụ mép giấy/cạnh bàn)
        if abs(skew) <= max_angle:
            angles.append(skew)
            weights.append(area)

    if not angles:
        return image.copy()

    # Trung vị có trọng số theo diện tích vùng dòng chữ
    order = np.argsort(angles)
    sorted_angles = np.asarray(angles, dtype=np.float64)[order]
    sorted_weights = np.asarray(weights, dtype=np.float64)[order]
    cum_weights = np.cumsum(sorted_weights)
    median_angle = float(
        sorted_angles[np.searchsorted(cum_weights, 0.5 * cum_weights[-1])]
    )

    # Tránh xoay khi góc quá nhỏ hoặc vượt ngưỡng an toàn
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
    Khử nhiễu ảnh màu bằng Fast Non-Local Means Denoising.

    Tham số:
        image: Ảnh BGR dạng NumPy array.

    Trả về:
        Ảnh màu sau khi khử nhiễu.
    """
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        5,
        5,
        7,
        21
    )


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

    # Khử nhiễu nhẹ
    anh_khu_nhieu = cv2.fastNlMeansDenoising(
        anh_xam,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # Tăng tương phản bằng CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    anh_tang_tuong_phan = clahe.apply(anh_khu_nhieu)

    return anh_xam, anh_tang_tuong_phan
