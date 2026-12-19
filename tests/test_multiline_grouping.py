import numpy as np
import pandas as pd

from modules.grouping import gom_vung_thanh_dong_v2
from src.pipeline import clean_line_crop, crop_line_from_polygon


def test_grouping_does_not_merge_8_slanted_stacked_lines():
    # Exact bounding boxes measured on the real 8-line handwritten photo (debug_original.png)
    raw = [
        (273, 457, 225, 2251),
        (379, 557, 227, 2495),
        (451, 659, 219, 2327),
        (547, 745, 217, 2299),
        (618, 838, 208, 2184),
        (674, 944, 188, 2342),
        (757, 1045, 179, 2343),
        (978, 1118, 213, 789),
    ]
    rows = [
        {
            "vung_id": i + 1,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "do_tin_cay": 0.9,
            "poly": [[x1, y1 + 40], [x2, y1], [x2, y2 - 40], [x1, y2]],
        }
        for i, (y1, y2, x1, x2) in enumerate(raw)
    ]
    df = pd.DataFrame(rows)
    grouped = gom_vung_thanh_dong_v2(df)
    assert len(grouped) == 8
    assert grouped["thu_tu_doc_tam"].tolist() == list(range(1, 9))
    assert all(p is not None and len(p) == 4 for p in grouped["poly"].tolist())


def test_grouping_still_merges_side_by_side_fragments_on_same_line():
    df = pd.DataFrame(
        [
            {"vung_id": 1, "x1": 100, "y1": 200, "x2": 400, "y2": 260, "do_tin_cay": 0.9},
            {"vung_id": 2, "x1": 430, "y1": 205, "x2": 800, "y2": 265, "do_tin_cay": 0.9},
        ]
    )
    grouped = gom_vung_thanh_dong_v2(df)
    assert len(grouped) == 1
    assert int(grouped.iloc[0]["x1"]) == 100
    assert int(grouped.iloc[0]["x2"]) == 800
    assert int(grouped.iloc[0]["so_vung_gop"]) == 2


def test_crop_line_from_polygon_straightens_slanted_quad():
    img = np.full((600, 1200, 3), 255, dtype=np.uint8)
    # Tứ giác nghiêng dài ~800 px, cao ~80 px
    poly = [[150, 260], [950, 200], [956, 280], [156, 340]]
    # Đưa các đỉnh bị xáo thứ tự để xác nhận hàm tự chuẩn hóa (tl, tr, br, bl)
    shuffled_poly = [poly[2], poly[0], poly[3], poly[1]]

    crop = crop_line_from_polygon(img, shuffled_poly)
    assert crop is not None
    h, w = crop.shape[:2]
    assert w > 790 and w < 850
    assert h > 80 and h < 120


def test_clean_line_crop_whitens_background_and_erases_border_bleed():
    # Nền xám tối (110), dòng chữ chính ở giữa (y=48..72), và 2 mảnh mực dính mép trên/dưới
    img = np.full((120, 600, 3), 110, dtype=np.uint8)
    img[48:72, 80:520] = (30, 30, 30)      # nét chữ chính
    img[0:12, 150:200] = (30, 30, 30)      # mực dòng trên dính mép
    img[108:120, 300:350] = (30, 30, 30)   # mực dòng dưới dính mép

    out = clean_line_crop(img)
    assert out is not None and out.size > 0
    # Nền ở góc phải trên sau chuẩn hóa phải sáng trắng (> 220)
    assert float(out[2:6, -10:].mean()) > 220.0
    # Nét chữ chính vẫn giữ nguyên độ tối rõ nét (< 120)
    assert int(out.min()) < 120
    # Vùng mép trên/dưới nơi từng có nét thừa đã được làm sạch trắng
    assert float(out[0:6, :].mean()) > 235.0
    assert float(out[-6:, :].mean()) > 235.0
