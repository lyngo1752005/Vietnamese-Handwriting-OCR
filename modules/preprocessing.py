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

import cv2


def deskew_image(image):
    """
    Chỉnh độ nghiêng của ảnh.

    Tham số:
        image: Ảnh BGR dạng NumPy array, thường lấy từ cv2.imread().

    Trả về:
        Ảnh sau khi chỉnh nghiêng. Nếu không tìm thấy vùng chữ hoặc góc
        nghiêng rất nhỏ thì trả về bản sao của ảnh ban đầu.
    """
    if image is None:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc đang là None.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Nhị phân hóa để xác định vùng chữ
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    coords = cv2.findNonZero(binary)

    if coords is None:
        return image.copy()

    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Tránh xoay khi góc quá nhỏ
    if abs(angle) < 0.3:
        return image.copy()

    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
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
