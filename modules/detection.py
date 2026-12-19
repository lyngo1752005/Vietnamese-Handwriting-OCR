"""Detection vùng chữ bằng PaddleOCR PP-OCRv5 Mobile Detection.

Hàm công khai:
    phat_hien_vung_chu(anh_dau_vao, mo_hinh=None) -> pandas.DataFrame

Đầu vào có thể là đường dẫn ảnh, PIL.Image hoặc numpy.ndarray.
Kết quả có các cột: vung_id, x1, y1, x2, y2, do_tin_cay.
"""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from PIL import Image

_mo_hinh_detection = None


def _lay_gia_tri(obj, ten):
    if isinstance(obj, dict):
        return obj.get(ten)
    return getattr(obj, ten, None)


def _tach_detection_result(phan_tu):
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
    polys = raw.get("dt_polys", _lay_gia_tri(phan_tu, "dt_polys"))
    scores = raw.get("dt_scores", _lay_gia_tri(phan_tu, "dt_scores"))
    return polys, scores


def tai_mo_hinh_detection(device="cpu"):
    """Khởi tạo PP-OCRv5 một lần và tái sử dụng."""
    global _mo_hinh_detection
    if _mo_hinh_detection is None:
        from paddleocr import TextDetection
        _mo_hinh_detection = TextDetection(
            model_name="PP-OCRv5_mobile_det",
            device=device,
            enable_mkldnn=False,
            limit_side_len=1280,
            limit_type="max",
            thresh=0.25,
            box_thresh=0.40,
            unclip_ratio=1.12,
        )
    return _mo_hinh_detection


def _chuan_bi_anh(anh_dau_vao):
    """Trả về (đường_dẫn_tạm, có_phải_xóa_không)."""
    if isinstance(anh_dau_vao, (str, Path)):
        duong_dan = Path(anh_dau_vao)
        if not duong_dan.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {duong_dan}")
        return str(duong_dan), False

    if isinstance(anh_dau_vao, Image.Image):
        anh = anh_dau_vao.convert("RGB")
    elif isinstance(anh_dau_vao, np.ndarray):
        anh = Image.fromarray(anh_dau_vao).convert("RGB")
    else:
        raise TypeError("Ảnh phải là đường dẫn, PIL.Image hoặc numpy.ndarray.")

    tep = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tep.close()
    anh.save(tep.name)
    return tep.name, True


def phat_hien_vung_chu(anh_dau_vao, mo_hinh=None):
    """Chạy Detection trực tiếp trên ảnh, không phụ thuộc mã trang/CSV."""
    detector = mo_hinh or tai_mo_hinh_detection()
    duong_dan, can_xoa = _chuan_bi_anh(anh_dau_vao)
    try:
        ket_qua = detector.predict(input=duong_dan)
        cac_vung = []
        for phan_tu in ket_qua:
            polys, scores = _tach_detection_result(phan_tu)
            if polys is None:
                raise ValueError("PP-OCRv5 không trả về dt_polys.")
            polys = np.asarray(polys)
            scores = np.asarray(scores) if scores is not None else np.ones(len(polys))
            for i, poly in enumerate(polys):
                poly = np.asarray(poly)
                x1, y1 = poly.min(axis=0)
                x2, y2 = poly.max(axis=0)
                if (x2 - x1) < 8 or (y2 - y1) < 8:
                    continue
                poly_pts = (
                    [[float(pt[0]), float(pt[1])] for pt in poly]
                    if len(poly) >= 4
                    else None
                )
                cac_vung.append({
                    "vung_id": len(cac_vung) + 1,
                    "x1": int(x1), "y1": int(y1),
                    "x2": int(x2), "y2": int(y2),
                    "do_tin_cay": float(scores[i]) if i < len(scores) else None,
                    "poly": poly_pts,
                })
        return pd.DataFrame(cac_vung, columns=[
            "vung_id", "x1", "y1", "x2", "y2", "do_tin_cay", "poly"
        ])
    finally:
        if can_xoa:
            try:
                os_remove = __import__("os").remove
                os_remove(duong_dan)
            except OSError:
                pass
