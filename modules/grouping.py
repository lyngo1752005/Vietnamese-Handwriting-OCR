"""Grouping V2 và Reading Order, chuyển từ Cell 25 của Notebook T22."""
import numpy as np
import pandas as pd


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


def gom_vung_thanh_dong_v2(df, nguong_giao_doc=0.35, nguong_tam_y=0.55):
    """Gom các BBox Detection thành dòng; thứ tự đọc trên xuống, trái qua phải."""
    cot_ket_qua = [
        "ma_dong", "thu_tu_doc_tam",
        "x1", "y1", "x2", "y2", "so_vung_gop"
    ]
    if df is None or df.empty:
        return pd.DataFrame(columns=cot_ket_qua)

    d = df.copy()
    for c in ["x1", "y1", "x2", "y2"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["x1", "y1", "x2", "y2"])
    d = d[(d["x2"] > d["x1"]) & (d["y2"] > d["y1"])].copy()
    if d.empty:
        return pd.DataFrame(columns=cot_ket_qua)

    d["tam_y"] = (d["y1"] + d["y2"]) / 2
    d["cao"] = d["y2"] - d["y1"]
    chieu_cao_tb = float(d["cao"].median())
    d = d.sort_values(["tam_y", "x1"]).reset_index(drop=True)
    nhom = []

    for _, r in d.iterrows():
        nhom_phu_hop = []
        for idx, g in enumerate(nhom):
            tam_nhom = float(np.median(g["cac_tam_y"]))
            cao_nhom = float(np.median(g["cac_chieu_cao"]))
            giao = max(
                0,
                min(float(r["y2"]), g["y2"]) - max(float(r["y1"]), g["y1"])
            )
            ti_le_giao = giao / max(1, min(float(r["cao"]), cao_nhom))
            khoang_cach_tam = abs(float(r["tam_y"]) - tam_nhom)
            dieu_kien_tam = khoang_cach_tam <= nguong_tam_y * max(
                cao_nhom, float(r["cao"]), chieu_cao_tb
            )
            if ti_le_giao >= nguong_giao_doc and dieu_kien_tam:
                nhom_phu_hop.append((khoang_cach_tam, idx))

        if not nhom_phu_hop:
            nhom.append({
                "cac_tam_y": [float(r["tam_y"])],
                "cac_chieu_cao": [float(r["cao"])],
                "x1": float(r["x1"]), "y1": float(r["y1"]),
                "x2": float(r["x2"]), "y2": float(r["y2"]),
                "so_vung_gop": 1
            })
        else:
            _, idx_tot = min(nhom_phu_hop)
            g = nhom[idx_tot]
            g["cac_tam_y"].append(float(r["tam_y"]))
            g["cac_chieu_cao"].append(float(r["cao"]))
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
            "so_vung_gop": g["so_vung_gop"]
        })
    return pd.DataFrame(ket_qua, columns=cot_ket_qua)
