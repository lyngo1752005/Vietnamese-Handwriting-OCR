
"""TV3: Điều phối quy trình OCR bằng các module TV1 + TV2."""

from dataclasses import dataclass
from pathlib import Path
import os

import cv2
import numpy as np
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
    ocr_seconds: float | None = None
    line_boxes: list[dict] | None = None


def _sap_xep_4_goc(poly):
    """Chuẩn hóa 4 đỉnh tứ giác về đúng thứ tự (tl, tr, br, bl)."""
    pts = np.asarray(poly, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] != 2:
        return None
    if pts.shape[0] > 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)

    order_x = pts[np.argsort(pts[:, 0])]
    left = order_x[:2]
    right = order_x[2:]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def crop_line_from_polygon(image, poly, pad_x_ratio=0.08, pad_y_ratio=0.01):
    """Cắt và nắn phẳng 1 dòng chữ nghiêng theo polygon 4 góc."""
    quad = _sap_xep_4_goc(poly)
    if quad is None:
        return None

    tl, tr, br, bl = quad
    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))

    out_w = max(width_top, width_bottom)
    out_h = max(height_left, height_right)
    if out_w < 8 or out_h < 8:
        return None

    # Tính trục dọc dòng (u_x) và vuông góc với dòng (u_y)
    vx = (tr - tl) + (br - bl)
    norm_x = float(np.linalg.norm(vx))
    u_x = vx / norm_x if norm_x > 1e-5 else np.array([1.0, 0.0], dtype=np.float32)

    vy = (bl - tl) + (br - tr)
    norm_y = float(np.linalg.norm(vy))
    u_y = vy / norm_y if norm_y > 1e-5 else np.array([0.0, 1.0], dtype=np.float32)

    pad_x = max(6.0, float(pad_x_ratio) * out_h)
    pad_y = max(4.0, float(pad_y_ratio) * out_h)

    expanded = np.array(
        [
            tl - u_x * pad_x - u_y * pad_y,
            tr + u_x * pad_x - u_y * pad_y,
            br + u_x * pad_x + u_y * pad_y,
            bl - u_x * pad_x + u_y * pad_y,
        ],
        dtype=np.float32,
    )

    dst_w = max(8, int(round(out_w + 2.0 * pad_x)))
    dst_h = max(8, int(round(out_h + 2.0 * pad_y)))
    dst = np.array(
        [[0.0, 0.0], [dst_w - 1.0, 0.0], [dst_w - 1.0, dst_h - 1.0], [0.0, dst_h - 1.0]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(expanded, dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped if warped.size > 0 else None


def clean_line_crop(bgr):
    """Chuẩn hóa ảnh cắt dòng chữ để khớp miền dữ liệu nền trắng của TrOCR.

    1. Khử bóng tối nền giấy (giữ nguyên sắc nét chữ, không nhị phân hóa cứng).
    2. Xóa các nét mực thừa từ dòng trên/dưới bị dính sát mép trên/dưới.
    3. Cắt gọn theo chiều dọc quanh vùng chữ chính và thêm viền trắng đồng đều.
    """
    if bgr is None or bgr.size == 0:
        return bgr

    h, w = bgr.shape[:2]
    if h < 12 or w < 12:
        return bgr

    if bgr.ndim == 2:
        bgr_img = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr_img = bgr

    # 1. Chia cho nền làm mượt theo từng kênh màu để chuyển nền xám tối -> trắng sạch
    k = max(31, (min(h, w) // 2) | 1)
    bgr_f = bgr_img.astype(np.float32)
    norm_channels = []
    for c in range(3):
        ch = bgr_f[:, :, c]
        bg = np.maximum(cv2.GaussianBlur(ch, (k, k), 0), 1.0)
        norm_ch = np.clip((ch / bg) * 248.0, 0.0, 255.0)
        norm_channels.append(norm_ch)
    norm_bgr = np.stack(norm_channels, axis=2)

    gray_norm = cv2.cvtColor(norm_bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    p1, p88 = np.percentile(gray_norm, [1, 88])
    if p88 - p1 > 18:
        stretched = np.clip(
            15.0 + (norm_bgr - float(p1)) * (235.0 / float(p88 - p1)),
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        stretched = norm_bgr.astype(np.uint8)

    # 2. Xóa nét thừa của dòng kế cận chạm sát mép trên/dưới (không đi vào vùng giữa)
    gray_s = cv2.cvtColor(stretched, cv2.COLOR_BGR2GRAY)
    ink = (gray_s < 185).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = stretched.copy()
    remove_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        y = stats[lbl, cv2.CC_STAT_TOP]
        bh = stats[lbl, cv2.CC_STAT_HEIGHT]
        y_end = y + bh
        touches_top = (y <= 2) and (y_end < int(h * 0.36))
        touches_bot = (y_end >= h - 2) and (y > int(h * 0.64))
        if touches_top or touches_bot:
            remove_mask[labels == lbl] = 255
    if np.any(remove_mask):
        remove_mask = cv2.dilate(remove_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        cleaned[remove_mask > 0] = (250, 250, 250)

    # 3. Cắt gọn dọc quanh mực còn lại + thêm lề trắng đều cho TrOCR
    gray_c = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    ink2 = gray_c < 185
    row_has = np.where(ink2.sum(axis=1) > max(2, int(w * 0.002)))[0]
    if len(row_has) >= 8:
        ry1, ry2 = int(row_has[0]), int(row_has[-1]) + 1
        cleaned = cleaned[ry1:ry2, :]

    pad_v = max(8, int(cleaned.shape[0] * 0.14))
    pad_h = max(12, int(cleaned.shape[0] * 0.20))
    cleaned = cv2.copyMakeBorder(
        cleaned,
        pad_v,
        pad_v,
        pad_h,
        pad_h,
        cv2.BORDER_CONSTANT,
        value=(250, 250, 250),
    )
    return cleaned


def run_pipeline(
    image_path: str,
    recognizer,
    segmenter=None,
    auto_orient: bool = False,
    num_beams: int | None = None,
    max_new_tokens: int | None = None,
) -> OCRResult:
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
    print("\n========== DEBUG DETECTION ==========")
    print("Kích thước ảnh:", image.shape)
    print("Số vùng Detection:", len(df_detection))
    if not df_detection.empty:
        display_cols = [c for c in df_detection.columns if c != "poly"]
        print(df_detection[display_cols].to_string(index=False))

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
    if not df_grouping.empty:
        display_cols = [c for c in df_grouping.columns if c != "poly"]
        print(df_grouping[display_cols].to_string(index=False))

    if df_grouping.empty:
        raise ValueError(
            "Không thể gom các vùng chữ thành dòng."
        )

    # DEBUG: Vẽ các dòng cuối cùng sau Grouping (polygon nếu có) kèm số thứ tự
    debug_image = image.copy()
    for _, row in df_grouping.sort_values("thu_tu_doc_tam").iterrows():
        line_idx = int(row["thu_tu_doc_tam"])
        poly = row["poly"] if "poly" in df_grouping.columns else None
        if poly is not None:
            pts = np.asarray(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(debug_image, [pts], isClosed=True, color=(0, 0, 255), thickness=3)
            label_x, label_y = int(pts[:, 0, 0].min()), max(25, int(pts[:, 0, 1].min()) - 6)
        else:
            x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
            cv2.rectangle(debug_image, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label_x, label_y = x1, max(25, y1 - 6)
        cv2.putText(
            debug_image,
            str(line_idx),
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 0, 0),
            3,
            cv2.LINE_AA,
        )

    debug_path = Path.cwd() / "debug_detection.png"
    success = cv2.imwrite(str(debug_path), debug_image)
    print("\n========== DEBUG IMAGE ==========")
    print("Kích thước ảnh:", debug_image.shape)
    print("Đường dẫn:", debug_path)
    print("Lưu thành công:", success)

    # ==================================================
    # 5. CẮT TỪNG DÒNG VĂN BẢN (ưu tiên nắn phẳng theo polygon 4 góc)
    # ==================================================

    lines = []
    line_boxes = []

    padding_x = 10

    for _, row in df_grouping.sort_values(
        "thu_tu_doc_tam"
    ).iterrows():

        line_idx = int(row["thu_tu_doc_tam"])
        poly = row["poly"] if "poly" in df_grouping.columns else None

        x1 = max(0, int(row["x1"]) - padding_x)
        x2 = min(width, int(row["x2"]) + padding_x)
        pad_y = min(10, max(4, int(0.06 * (row["y2"] - row["y1"]))))
        y1 = max(0, int(row["y1"]) - pad_y)
        y2 = min(height, int(row["y2"]) + pad_y)

        crop = crop_line_from_polygon(image, poly) if poly is not None else None
        if crop is None:
            if x2 <= x1 or y2 <= y1:
                continue
            crop = image[y1:y2, x1:x2].copy()

        # Làm sáng nền giấy + loại nét thừa sát mép trước khi đưa vào TrOCR
        crop = clean_line_crop(crop)

        poly_out = None
        if poly is not None:
            ordered = _sap_xep_4_goc(poly)
            if ordered is not None:
                poly_out = [[float(pt[0]), float(pt[1])] for pt in ordered]

        lines.append({
            "line_index": line_idx,
            "reading_order": line_idx,
            "bbox": [x1, y1, x2, y2],
            "crop": crop
        })
        line_boxes.append({
            "line_index": line_idx,
            "bbox": [x1, y1, x2, y2],
            "poly": poly_out,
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

    rec_kwargs = {
        "page_id": Path(image_path).stem,
        "page_size": (width, height),
        "bgr": True,
    }
    if num_beams is not None:
        rec_kwargs["num_beams"] = num_beams
    if max_new_tokens is not None:
        rec_kwargs["max_new_tokens"] = max_new_tokens

    page = recognizer.recognize_page(lines, **rec_kwargs)
    ocr_seconds = page.get("seconds")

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
        applied_rotation=applied_rotation,
        ocr_seconds=ocr_seconds,
        line_boxes=line_boxes
    )
