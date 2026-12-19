"""
page_segmenter.py — ảnh trang -> danh sách dòng (crop + bbox + reading_order)

Ghép 2 phần của TV2:
  - T04: detector PP-OCRv5_server_det (kiến trúc DB) của PaddleOCR 3.x
  - T09: line_grouping(), crop_dong(), page_to_lines() (giữ nguyên tham số mặc định của TV2)

Đầu ra đúng định dạng mà recognize_lines.LineRecognizer.recognize_page() nhận.
"""
import numpy as np


# ---------------- T09 (copy từ notebook TV2) ----------------
def thong_tin_box(box):
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"BBox không hợp lệ: {box}")
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "tam_y": (y1 + y2) / 2, "cao": y2 - y1}


def cung_mot_dong(box_a, box_b, nguong_tam_y=0.60, nguong_chong_lan=0.30):
    a, b = thong_tin_box(box_a), thong_tin_box(box_b)
    kc_tam = abs(a["tam_y"] - b["tam_y"])
    cao_tb = (a["cao"] + b["cao"]) / 2
    giao = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    cao_nho = min(a["cao"], b["cao"])
    ti_le_giao = giao / cao_nho if cao_nho > 0 else 0.0
    return (kc_tam <= nguong_tam_y * cao_tb) or (ti_le_giao >= nguong_chong_lan)


def line_grouping(boxes, nguong_tam_y=0.60, nguong_chong_lan=0.30):
    if not boxes:
        return []
    boxes = [list(map(int, b)) for b in boxes]
    boxes.sort(key=lambda b: thong_tin_box(b)["tam_y"])
    groups = []
    for box in boxes:
        matched = [i for i, g in enumerate(groups)
                   if any(cung_mot_dong(box, old, nguong_tam_y, nguong_chong_lan) for old in g)]
        if not matched:
            groups.append([box])
        else:
            first = matched[0]
            groups[first].append(box)
            for idx in reversed(matched[1:]):
                groups[first].extend(groups[idx])
                del groups[idx]
    for g in groups:
        g.sort(key=lambda b: b[0])
    groups.sort(key=lambda g: float(np.mean([thong_tin_box(b)["tam_y"] for b in g])))
    return groups


def crop_dong(anh, boxes, padding_x=10, padding_y=18):
    if anh is None or anh.size == 0 or not boxes:
        return None, None
    H, W = anh.shape[:2]
    infos = [thong_tin_box(b) for b in boxes]
    x1 = max(0, int(np.floor(min(b["x1"] for b in infos))) - padding_x)
    y1 = max(0, int(np.floor(min(b["y1"] for b in infos))) - padding_y)
    x2 = min(W, int(np.ceil(max(b["x2"] for b in infos))) + padding_x)
    y2 = min(H, int(np.ceil(max(b["y2"] for b in infos))) + padding_y)
    if x2 <= x1 or y2 <= y1:
        return None, None
    return anh[y1:y2, x1:x2].copy(), [x1, y1, x2, y2]


def page_to_lines(anh_trang, boxes, padding_x=10, padding_y=18,
                  nguong_tam_y=0.60, nguong_chong_lan=0.30):
    if anh_trang is None or not isinstance(anh_trang, np.ndarray) or anh_trang.size == 0:
        raise ValueError("Ảnh trang đầu vào rỗng hoặc không hợp lệ.")
    if not boxes:
        return []
    boxes = [[int(round(float(v))) for v in b] for b in boxes]
    ket_qua = []
    for thu_tu, nhom in enumerate(line_grouping(boxes, nguong_tam_y, nguong_chong_lan), start=1):
        crop, bbox = crop_dong(anh_trang, nhom, padding_x, padding_y)
        if crop is None or crop.size == 0:
            continue
        ket_qua.append({"line_index": thu_tu, "reading_order": thu_tu,
                        "bbox": bbox, "crop": crop, "boxes": nhom})
    return ket_qua


# ---------------- T04 detector + ghép ----------------
class PageSegmenter:
    """Nạp detector MỘT lần; segment(ảnh BGR) -> list dòng cho recognize_page()."""

    def __init__(self, device="cpu", score_thresh=0.3, model_name="PP-OCRv5_server_det"):
        from paddleocr import TextDetection   # import muộn để file vẫn import được khi chưa cài paddle
        self.detector = TextDetection(model_name=model_name, device=device)
        self.score_thresh = score_thresh

    def detect_boxes(self, anh_bgr):
        preds = self.detector.predict(anh_bgr, batch_size=1)
        if not preds:
            return []
        res = preds[0].json
        res = res.get("res", res)
        polys = res.get("dt_polys", [])
        scores = res.get("dt_scores", [1.0] * len(polys))
        H, W = anh_bgr.shape[:2]
        boxes = []
        for poly, sc in zip(polys, scores):
            if float(sc) < self.score_thresh:
                continue
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x2, y2 = min(W, int(np.ceil(pts[:, 0].max()))), min(H, int(np.ceil(pts[:, 1].max())))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
        return boxes

    def segment(self, anh_bgr, padding_x=10, padding_y=18):
        lines = page_to_lines(anh_bgr, self.detect_boxes(anh_bgr), padding_x, padding_y)
        if not lines:   # không tìm thấy chữ -> coi cả ảnh là 1 dòng
            H, W = anh_bgr.shape[:2]
            lines = [{"line_index": 1, "reading_order": 1, "bbox": [0, 0, W, H],
                      "crop": anh_bgr.copy(), "boxes": []}]
        return lines
