"""
T26 - Tái cấu trúc văn bản OCR thành các đoạn.
Chuyển logic từ notebook T26_T28_hoan_thien_da_bo_sung.ipynb.

Đầu vào: DataFrame hoặc CSV dòng OCR.
Hỗ trợ cột nội dung T26: noi_dung_du_doan và các tên phổ biến khác.
"""

from pathlib import Path
import re
import pandas as pd


COT_VAN_BAN = (
    "noi_dung_du_doan", "recognized_text", "text",
    "prediction", "noi_dung", "ocr_text", "transcription"
)
COT_THU_TU = ("thu_tu_doc_tam", "reading_order", "line_index", "stt")
COT_TOA_DO = {
    "x1": ("x1", "left", "xmin", "x_min"),
    "y1": ("y1", "top", "ymin", "y_min"),
    "x2": ("x2", "right", "xmax", "x_max"),
    "y2": ("y2", "bottom", "ymax", "y_max"),
}


def _tim_cot(df, cac_ten):
    """Tìm tên cột không phân biệt chữ hoa/chữ thường."""
    bang_ten = {str(c).lower(): c for c in df.columns}
    for ten in cac_ten:
        if ten.lower() in bang_ten:
            return bang_ten[ten.lower()]
    return None


def doc_bang_dong(du_lieu):
    """
    Đọc CSV hoặc DataFrame dòng OCR và chuẩn hóa cột.

    Trả về DataFrame có các cột:
    text_chuan, reading_order_chuan, x1, y1, x2, y2.
    """
    if isinstance(du_lieu, pd.DataFrame):
        df = du_lieu.copy()
    else:
        df = pd.read_csv(du_lieu, encoding="utf-8-sig")

    cot_text = _tim_cot(df, COT_VAN_BAN)
    if cot_text is None:
        raise ValueError(
            "Không tìm thấy cột văn bản OCR. "
            f"Các cột hiện có: {list(df.columns)}"
        )

    cot_order = _tim_cot(df, COT_THU_TU)
    if cot_order:
        df["_thu_tu_sap_xep"] = pd.to_numeric(df[cot_order], errors="coerce")
        df = df.sort_values("_thu_tu_sap_xep", kind="stable", na_position="last")

    df = df.copy()
    df["text_chuan"] = df[cot_text].fillna("").astype(str).str.strip()
    df["reading_order_chuan"] = range(1, len(df) + 1)

    for cot_dich, ung_vien in COT_TOA_DO.items():
        cot_nguon = _tim_cot(df, ung_vien)
        if cot_nguon:
            df[cot_dich] = pd.to_numeric(df[cot_nguon], errors="coerce")
        else:
            df[cot_dich] = float("nan")

    return df.drop(columns=["_thu_tu_sap_xep"], errors="ignore")


def la_dau_muc(text):
    """Nhận diện sơ bộ đầu mục/đánh số/danh sách theo quy tắc notebook T26."""
    return bool(re.match(
        r"^(第|[IVX]+[.)]|\d+(?:\.\d+)*[.)]?\s|[-•●▪]|[A-ZĐ][.)])",
        str(text).strip()
    ))


def nhom_dong_thanh_doan(df, he_so_khoang_cach=1.65):
    """
    Gom các dòng OCR thành đoạn.

    Tách đoạn khi:
    - Dòng mới có dấu hiệu là đầu mục; hoặc
    - Khoảng cách dọc giữa hai dòng vượt median chiều cao dòng * hệ số.

    Nếu thiếu tọa độ y, chỉ dùng dấu hiệu đầu mục và giữ thứ tự đọc.
    """
    if df is None or len(df) == 0:
        return []

    if "text_chuan" not in df.columns:
        df = doc_bang_dong(df)
    else:
        df = df.copy()

    if "reading_order_chuan" not in df.columns:
        df["reading_order_chuan"] = range(1, len(df) + 1)

    for cot in ("y1", "y2"):
        if cot not in df.columns:
            df[cot] = float("nan")

    df = df.sort_values("reading_order_chuan", kind="stable").reset_index(drop=True)
    do_cao = (pd.to_numeric(df["y2"], errors="coerce") -
              pd.to_numeric(df["y1"], errors="coerce")).dropna()
    nguong = float(do_cao.median()) * he_so_khoang_cach if len(do_cao) else None
    co_y = df["y1"].notna().sum() >= max(2, int(len(df) * 0.6))

    cac_doan, hien_tai, y_truoc = [], [], None
    for _, dong in df.iterrows():
        text = str(dong.get("text_chuan", "")).strip()
        if not text:
            continue

        y = dong.get("y1")
        y = float(y) if pd.notna(y) else None
        tach = bool(hien_tai) and la_dau_muc(text)

        if hien_tai and co_y and y is not None and y_truoc is not None and nguong:
            tach = tach or (y - y_truoc > nguong)

        if tach:
            cac_doan.append(hien_tai)
            hien_tai = []

        hien_tai.append(dong.to_dict())
        y2 = dong.get("y2")
        y_truoc = float(y2) if pd.notna(y2) else y

    if hien_tai:
        cac_doan.append(hien_tai)
    return cac_doan


def tai_cau_truc_csv(duong_dan_csv, he_so_khoang_cach=1.65):
    """Hàm tiện ích: đọc CSV và trả về danh sách các đoạn."""
    df = doc_bang_dong(duong_dan_csv)
    return nhom_dong_thanh_doan(df, he_so_khoang_cach=he_so_khoang_cach)
