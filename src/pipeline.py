
"""TV3: Điều phối quy trình OCR bằng các module TV1 + TV2."""

from dataclasses import dataclass
from pathlib import Path
import os

import cv2
import pandas as pd

from modules.preprocessing import auto_orient_image, deskew_image, denoise_image
from modules.detection import phat_hien_vung_chu
from modules.grouping import gom_vung_thanh_dong_v2
from modules.reconstruction import nhom_dong_thanh_doan


@dataclass
class OCRResult:
    faithful_text: str
    corrected_text: str | None = None
    line_texts: list[str] | None = None
    line_details: list[dict] | None = None
    paragraphs: list | None = None
    applied_rotation: int = 0


def run_pipeline(image_path: str, recognizer, segmenter=None, auto_orient: bool = False) -> OCRResult:
    """
    Quy trình:
    1. Đọc ảnh.
    2. Tiền xử lý.
    3. Detection.
    4. Grouping và Reading Order.
    5. Crop từng dòng.
    6. Nhận dạng bằng TrOCR TV1.
    7. Tái cấu trúc văn bản thành đoạn.
    """

    # ==================================================
    # 1. ĐỌC ẢNH
    # ==================================================

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            "Không thể đọc ảnh: " + str(image_path)
        )

    height, width = image.shape[:2]

    # ==================================================
    # 2. TIỀN XỬ LÝ ẢNH - TV2
    # ==================================================

    # DEBUG: Lưu ảnh gốc trước tiền xử lý
    cv2.imwrite("debug_original.png", image)

    # Tự động xoay đúng chiều chữ (0/90/180/270°) nếu bật auto_orient
    if auto_orient:
        image, applied_rotation = auto_orient_image(image)
        if applied_rotation:
            print(f"Auto-oriented image by {applied_rotation} degrees CCW")
    else:
        applied_rotation = 0

    height, width = image.shape[:2]

    # Chữ viết tay dễ làm deskew ước lượng sai góc; chỉ bật theo yêu cầu.
    if os.getenv("OCR_DESKEW", "0") == "1":
        image = deskew_image(image)

    # DEBUG: Lưu ảnh sau Deskew
    cv2.imwrite("debug_after_deskew.png", image)

    # Chỉ khử nhiễu khi cần; NLM không còn chạy mặc định trong pipeline.
    if os.getenv("OCR_DENOISE", "0") == "1":
        image = denoise_image(image)
    height, width = image.shape[:2]

    # DEBUG: Lưu ảnh sau Denoise
    cv2.imwrite("debug_after_denoise.png", image)

    print("\n========== DEBUG PREPROCESSING ==========")
    print("Kích thước ảnh:", image.shape)
    print("Kiểu dữ liệu:", image.dtype)

    # ==================================================
    # 3. DETECTION - TV2
    # ==================================================

    # Detection nhận numpy.ndarray theo thứ tự RGB.
    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    df_detection = phat_hien_vung_chu(image_rgb)
    # DEBUG: Vẽ các vùng Detection lên ảnh
    debug_image = image.copy()

    for _, row in df_detection.iterrows():
        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])

        cv2.rectangle(
            debug_image,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            3
        )

    debug_path = Path.cwd() / "debug_detection.png"

    success = cv2.imwrite(str(debug_path), debug_image)

    print("\n========== DEBUG IMAGE ==========")
    print("Kích thước ảnh:", debug_image.shape)
    print("Đường dẫn:", debug_path)
    print("Lưu thành công:", success)

    cv2.imwrite("debug_detection.png", debug_image)

    print("Đã lưu ảnh debug_detection.png")
    print("\n========== DEBUG DETECTION ==========")
    print("Kích thước ảnh:", image.shape)
    print("Số vùng Detection:", len(df_detection))
    print(df_detection.to_string(index=False))

    if df_detection.empty:
        raise ValueError(
            "Không phát hiện được vùng văn bản trong ảnh."
        )

    
    # ==================================================
    # 4. GROUPING VÀ READING ORDER - TV2
    # ==================================================

    df_grouping = gom_vung_thanh_dong_v2(df_detection)

    print("\n========== DEBUG GROUPING ==========")
    print("Số dòng sau Grouping:", len(df_grouping))
    print(df_grouping.to_string(index=False))

    if df_grouping.empty:
        raise ValueError(
            "Không thể gom các vùng chữ thành dòng."
        )

    # ==================================================
    # 5. CẮT TỪNG DÒNG VĂN BẢN
    # ==================================================

    lines = []

    padding_x = 10
    padding_y = 18

    for _, row in df_grouping.sort_values(
        "thu_tu_doc_tam"
    ).iterrows():

        x1 = max(0, int(row["x1"]) - padding_x)
        y1 = max(0, int(row["y1"]) - padding_y)

        x2 = min(width, int(row["x2"]) + padding_x)
        y2 = min(height, int(row["y2"]) + padding_y)

        if x2 <= x1 or y2 <= y1:
            continue

        crop = image[y1:y2, x1:x2].copy()

        lines.append({
            "line_index": int(row["thu_tu_doc_tam"]),
            "reading_order": int(row["thu_tu_doc_tam"]),
            "bbox": [x1, y1, x2, y2],
            "crop": crop
        })

    if not lines:
        raise ValueError(
            "Không tạo được ảnh cắt cho các dòng văn bản."
        )
    
    # DEBUG CROP: Đặt sau khi đã tạo xong lines
    print("\n========== DEBUG CROP ==========")

    for line in lines:
        crop = line["crop"]

        print(
            "Dòng:", line["line_index"],
            "| BBox:", line["bbox"],
            "| Kích thước crop:", crop.shape
        )
    # DEBUG: Lưu ảnh crop để kiểm tra
    for line in lines:
        crop = line["crop"]

        output_path = f"debug_crop_line_{line['line_index']}.png"

        cv2.imwrite(output_path, crop)

        print("Đã lưu ảnh crop:", output_path)
    # ==================================================
    # 6. NHẬN DẠNG VĂN BẢN - TV1 TrOCR
    # ==================================================

    page = recognizer.recognize_page(
        lines,
        page_id=Path(image_path).stem,
        page_size=(width, height),
        bgr=True
    )

    line_details = page.get("lines", [])

    line_texts = [
        line.get("text", "").strip()
        for line in line_details
    ]

    faithful_text = page.get("text", "").strip()

    if not faithful_text and line_texts:
        faithful_text = "\n".join(line_texts)

    # 7. TÁI CẤU TRÚC VĂN BẢN - TV2
    # ==================================================

    reconstruction_data = []

    for index, line in enumerate(line_details):
        bbox = line.get("bbox")

        if bbox is None:
            bbox = lines[index].get("bbox")

        if bbox is None:
            continue

        reconstruction_data.append({
            "noi_dung_du_doan": line.get("text", ""),
            "thu_tu_doc_tam": line.get(
                "reading_order",
                lines[index].get("reading_order")
            ),
            "x1": bbox[0],
            "y1": bbox[1],
            "x2": bbox[2],
            "y2": bbox[3]
        })

    # Chuyển dữ liệu dòng OCR thành DataFrame
    df_reconstruction = pd.DataFrame(reconstruction_data)

    # Gom các dòng thành đoạn văn
    paragraphs = nhom_dong_thanh_doan(df_reconstruction)

    # ==================================================
    # 8. TRẢ KẾT QUẢ
    # ==================================================

    return OCRResult(
        faithful_text=faithful_text,
        corrected_text=None,
        line_texts=line_texts,
        line_details=line_details,
        paragraphs=paragraphs,
        applied_rotation=applied_rotation
    )
