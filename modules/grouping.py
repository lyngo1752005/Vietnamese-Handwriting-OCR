"""Grouping V2 và Reading Order, chuyển từ Cell 25 của Notebook T22."""
import cv2
import numpy as np
import pandas as pd


def _hop_nhat_poly(polys):
    """Giữ polygon 4 đỉnh nếu có 1 vùng, hoặc lấy minAreaRect nếu gộp nhiều mảnh."""
    hop_le = []
    for p in polys:
        if p is None:
            continue
        arr = np.asarray(p, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] == 2:
            hop_le.append(arr)
    if not hop_le:
        return None
    if len(hop_le) == 1 and hop_le[0].shape[0] == 4:
        return [[float(pt[0]), float(pt[1])] for pt in hop_le[0]]
    pts = np.vstack(hop_le)
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    return [[float(pt[0]), float(pt[1])] for pt in box]


def _thong_tin_box(box):
    """Validate [x1, y1, x2, y2] and return its geometry."""
    if len(box) != 4:
        raise ValueError(f"BBox must contain four coordinates: {box}")
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox: {box}")
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "tam_y": (y1 + y2) / 2, "cao": y2 - y1,
    }


def _cung_mot_dong(box_a, box_b, nguong_tam_y, nguong_chong_lan):
    a, b = _thong_tin_box(box_a), _thong_tin_box(box_b)
    khoang_cach_tam = abs(a["tam_y"] - b["tam_y"])
    chieu_cao_tb = (a["cao"] + b["cao"]) / 2
    giao = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    ti_le_giao = giao / min(a["cao"], b["cao"])
    return (
        khoang_cach_tam <= nguong_tam_y * chieu_cao_tb
        or ti_le_giao >= nguong_chong_lan
    )


def line_grouping(boxes, nguong_tam_y=0.60, nguong_chong_lan=0.30):
    """Group [x1, y1, x2, y2] boxes into text lines, in reading order.

    Returns a list of groups; boxes in each group are ordered left-to-right,
    and groups are ordered top-to-bottom. The thresholds match T09.
    """
    if boxes is None or len(boxes) == 0:
        return []

    boxes = [[int(round(float(v))) for v in box] for box in boxes]
    for box in boxes:
        _thong_tin_box(box)
    boxes.sort(key=lambda box: _thong_tin_box(box)["tam_y"])

    groups = []
    for box in boxes:
        matched = [
            i for i, group in enumerate(groups)
            if any(
                _cung_mot_dong(box, old, nguong_tam_y, nguong_chong_lan)
                for old in group
            )
        ]
        if not matched:
            groups.append([box])
            continue

        first = matched[0]
        groups[first].append(box)
        for idx in reversed(matched[1:]):
            groups[first].extend(groups[idx])
            del groups[idx]

    for group in groups:
        group.sort(key=lambda box: box[0])
    groups.sort(key=lambda group: np.mean([
        _thong_tin_box(box)["tam_y"] for box in group
    ]))
    return groups


def gom_vung_thanh_dong_v2(
    df,
    nguong_giao_doc=0.35,
    nguong_tam_y=0.55,
    nguong_chong_ngang_toi_da=0.35,
):
    """Gom các BBox Detection thành dòng; thứ tự đọc trên xuống, trái qua phải.

    - Không gộp 2 vùng xếp chồng nhau theo chiều dọc (độ chồng lấn theo trục X
      lớn hơn `nguong_chong_ngang_toi_da`).
    - Dùng chiều cao nhỏ hơn `min(cao_nhom, r['cao'])` để tránh 1 box lỗi cao
      bất thường nuốt các dòng lân cận.
    - Giữ lại polygon 4 góc (`poly`) nếu dữ liệu đầu vào có cột `poly`.
    """
    cot_ket_qua = [
        "ma_dong", "thu_tu_doc_tam",
        "x1", "y1", "x2", "y2", "so_vung_gop", "poly"
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=cot_ket_qua)

    d = df.copy()
    has_poly = "poly" in d.columns
    for c in ["x1", "y1", "x2", "y2"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["x1", "y1", "x2", "y2"])
    d = d[(d["x2"] > d["x1"]) & (d["y2"] > d["y1"])].copy()
    if d.empty:
        return pd.DataFrame(columns=cot_ket_qua)

    d["tam_y"] = (d["y1"] + d["y2"]) / 2
    d["cao"] = d["y2"] - d["y1"]
    d = d.sort_values(["tam_y", "x1"]).reset_index(drop=True)
    nhom = []

    for _, r in d.iterrows():
        poly_r = r["poly"] if has_poly else None
        nhom_phu_hop = []
        for idx, g in enumerate(nhom):
            # Chặn gộp 2 dòng nằm chồng lên nhau cùng khoảng tọa độ X
            giao_ngang = max(
                0.0,
                min(float(r["x2"]), g["x2"]) - max(float(r["x1"]), g["x1"]),
            )
            rong_r = max(1.0, float(r["x2"]) - float(r["x1"]))
            rong_g = max(1.0, g["x2"] - g["x1"])
            ti_le_giao_ngang = giao_ngang / min(rong_r, rong_g)
            if ti_le_giao_ngang > nguong_chong_ngang_toi_da:
                continue

            tam_nhom = float(np.median(g["cac_tam_y"]))
            cao_nhom = float(np.median(g["cac_chieu_cao"]))
            giao = max(
                0.0,
                min(float(r["y2"]), g["y2"]) - max(float(r["y1"]), g["y1"])
            )
            cao_nho_nhat = max(1.0, min(float(r["cao"]), cao_nhom))
            ti_le_giao = giao / cao_nho_nhat
            khoang_cach_tam = abs(float(r["tam_y"]) - tam_nhom)
            dieu_kien_tam = khoang_cach_tam <= nguong_tam_y * cao_nho_nhat
            if ti_le_giao >= nguong_giao_doc and dieu_kien_tam:
                nhom_phu_hop.append((khoang_cach_tam, idx))

        if not nhom_phu_hop:
            nhom.append({
                "cac_tam_y": [float(r["tam_y"])],
                "cac_chieu_cao": [float(r["cao"])],
                "cac_poly": [poly_r],
                "x1": float(r["x1"]), "y1": float(r["y1"]),
                "x2": float(r["x2"]), "y2": float(r["y2"]),
                "so_vung_gop": 1
            })
        else:
            _, idx_tot = min(nhom_phu_hop)
            g = nhom[idx_tot]
            g["cac_tam_y"].append(float(r["tam_y"]))
            g["cac_chieu_cao"].append(float(r["cao"]))
            g["cac_poly"].append(poly_r)
            g["x1"] = min(g["x1"], float(r["x1"]))
            g["y1"] = min(g["y1"], float(r["y1"]))
            g["x2"] = max(g["x2"], float(r["x2"]))
            g["y2"] = max(g["y2"], float(r["y2"]))
            g["so_vung_gop"] += 1

    # Reading Order hiện tại: trên xuống dưới, cùng cao độ thì trái sang phải.
    nhom = sorted(nhom, key=lambda g: (np.median(g["cac_tam_y"]), g["x1"]))
    ket_qua = []
    for i, g in enumerate(nhom, start=1):
        ket_qua.append({
            "ma_dong": i,
            "thu_tu_doc_tam": i,
            "x1": int(round(g["x1"])), "y1": int(round(g["y1"])),
            "x2": int(round(g["x2"])), "y2": int(round(g["y2"])),
            "so_vung_gop": g["so_vung_gop"],
            "poly": _hop_nhat_poly(g["cac_poly"]),
        })
    return pd.DataFrame(ket_qua, columns=cot_ket_qua)
