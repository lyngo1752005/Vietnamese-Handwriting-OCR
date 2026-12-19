"""
recognize_lines.py  (T11 — TV1)
===============================
Nhận dạng danh sách ảnh dòng chữ bằng TrOCR đã fine-tune và trả kết quả JSON theo dòng.

Đầu vào chấp nhận:
    - kết quả `page_to_lines(...)` của TV2 (T09): list dict có line_index, reading_order, bbox, crop
      (crop là mảng numpy BGR của OpenCV)
    - file metadata CSV của TV2 (page_id, line_id, crop_path, x1, y1, x2, y2)
    - danh sách ảnh: PIL.Image, mảng numpy, hoặc đường dẫn file

Cách dùng trong Python:
    from recognize_lines import LineRecognizer
    rec = LineRecognizer.from_selection(ROOT / "checkpoints/selected_v1.json", root=ROOT)
    page = rec.recognize_page(page_to_lines(anh_trang, boxes), page_id="trang_01",
                              page_size=(w, h))
    rec.save_json(rec.wrap_document([page], document_id="tai_lieu_01"), "ket_qua.json")

Dòng lệnh:
    python recognize_lines.py --checkpoint checkpoints/t08/base_v1/best \\
        --metadata reports/t09/trang_01_crop_metadata.csv --out ket_qua.json

Định dạng JSON (schema 1.0) — thống nhất với TV3 (T13):
{
  "schema_version": "1.0",
  "document_id": "...",
  "model": {"checkpoint": "...", "num_beams": 1, "max_new_tokens": 128, "recognizer_version": "1.0.0"},
  "pages": [
    {"page_id": "...", "width": 2480, "height": 3508,
     "text": "dòng 1\\ndòng 2",
     "lines": [
        {"line_id": 1, "reading_order": 1, "bbox": [x1, y1, x2, y2],
         "text": "...", "confidence": 0.97, "min_token_prob": 0.61,
         "n_tokens": 54, "hit_max_tokens": false, "suspicious": false}
     ]}
  ]
}
- bbox: toạ độ pixel trên ảnh trang gốc [x1, y1, x2, y2]; null nếu không có.
- confidence: exp(trung bình log-xác suất token) — điểm tin cậy SƠ BỘ, T25 hiệu chuẩn ngưỡng.
- suspicious: điểm cảnh báo (confidence hoặc min_token_prob, do T25 chọn) < ngưỡng, hoặc chạm giới hạn
  token; null nếu chưa có ngưỡng.
- text của trang = các dòng nối bằng "\\n" theo reading_order (Faithful OCR, chưa sửa lỗi).
"""

RECOGNIZER_VERSION = "1.1.0"   # 1.1.0: chọn điểm cảnh báo (confidence / min_token_prob)
SCHEMA_VERSION = "1.0"

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

import recognition_utils as ru
import trocr_finetune as ft


def _to_pil(image, bgr=True):
    """PIL / numpy (BGR nếu đến từ OpenCV) / đường dẫn -> PIL RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.ndim == 3 and arr.shape[2] == 3:
            if bgr:
                arr = arr[:, :, ::-1]
            return Image.fromarray(np.ascontiguousarray(arr))
    raise TypeError(f"Không đọc được ảnh kiểu {type(image)}")


def _bbox(line):
    if line.get("bbox") is not None:
        return [int(v) for v in line["bbox"]]
    if all(k in line for k in ("x1", "y1", "x2", "y2")):
        return [int(line[k]) for k in ("x1", "y1", "x2", "y2")]
    return None


class LineRecognizer:
    """Nạp checkpoint + processor MỘT lần, nhận dạng theo batch."""

    def __init__(self, checkpoint, device=None, num_beams=1, max_new_tokens=128,
                 batch_size=8, use_amp=True, suspicious_threshold=None,
                 suspicious_score="confidence", quantize_int8=False):
        import torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoint = str(checkpoint)
        self.processor, self.model = ru.load_trocr(model_name=self.checkpoint, device=self.device)
        self.model.eval()

        # Bật lại KV-cache cho decoder khi inference (checkpoint có thể lưu use_cache=false)
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        if hasattr(self.model.config, "decoder") and hasattr(self.model.config.decoder, "use_cache"):
            self.model.config.decoder.use_cache = True

        self.quantized_int8 = False
        if quantize_int8 and self.device.type == "cpu":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    warnings.simplefilter("ignore", UserWarning)
                    self.model = torch.ao.quantization.quantize_dynamic(
                        self.model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                self.model.eval()
                self.quantized_int8 = True
            except Exception as exc:
                print(f"[WARNING] Dynamic INT8 quantization failed, falling back to FP32: {exc}")

        self.num_beams = int(num_beams)
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = int(batch_size)
        self.amp_dtype = ft.pick_amp_dtype(self.device) if use_amp else None
        self.suspicious_threshold = suspicious_threshold
        assert suspicious_score in ("confidence", "min_token_prob")
        self.suspicious_score = suspicious_score

    @classmethod
    def from_selection(cls, selection_json, root=None, **kwargs):
        """Nạp theo file chọn checkpoint do T14/T21/T25 ghi (selected_v1.json, selected_final.json)."""
        with open(selection_json, encoding="utf-8") as f:
            sel = json.load(f)
        ckpt = Path(sel["checkpoint"])
        if root is not None and not ckpt.is_absolute():
            ckpt = Path(root) / ckpt
        params = {"num_beams": sel.get("num_beams", 1),
                  "max_new_tokens": sel.get("max_new_tokens", 128),
                  "suspicious_threshold": sel.get("suspicious_threshold"),
                  "suspicious_score": sel.get("suspicious_score") or "confidence"}
        params.update(kwargs)
        return cls(ckpt, **params)

    def model_info(self):
        return {"checkpoint": self.checkpoint, "num_beams": self.num_beams,
                "max_new_tokens": self.max_new_tokens,
                "batch_size": self.batch_size,
                "quantized_int8": self.quantized_int8,
                "suspicious_threshold": self.suspicious_threshold,
                "suspicious_score": self.suspicious_score,
                "recognizer_version": RECOGNIZER_VERSION}

    # ---------- nhận dạng ảnh ----------
    def recognize_images(self, images, bgr=True, num_beams=None, max_new_tokens=None):
        pil = [_to_pil(im, bgr=bgr) for im in images]
        beams = self.num_beams if num_beams is None else int(num_beams)
        max_tok = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        outs = ft.recognize_images(self.model, self.processor, pil, batch_size=self.batch_size,
                                   num_beams=beams, max_new_tokens=max_tok,
                                   amp_dtype=self.amp_dtype)
        for o in outs:
            o["suspicious"] = self._suspicious(o)
        return outs

    def _suspicious(self, o):
        if o.get("hit_max_tokens"):
            return True
        if self.suspicious_threshold is None:
            return None
        score = o.get(self.suspicious_score)
        return bool(score is not None and not np.isnan(score) and score < self.suspicious_threshold)

    # ---------- nhận dạng một trang ----------
    def recognize_page(self, lines, page_id=None, page_size=None, bgr=True,
                       num_beams=None, max_new_tokens=None):
        """lines: list dict (page_to_lines của TV2, hoặc dòng metadata có crop_path/x1..y2)."""
        if not lines:
            return {"page_id": page_id, "width": page_size[0] if page_size else None,
                    "height": page_size[1] if page_size else None, "text": "", "lines": [],
                    "seconds": 0.0}
        images = [ln["crop"] if "crop" in ln else ln["crop_path"] for ln in lines]
        t0 = time.time()
        outs = self.recognize_images(
            images, bgr=bgr, num_beams=num_beams, max_new_tokens=max_new_tokens
        )
        elapsed = time.time() - t0

        records = []
        for i, (ln, o) in enumerate(zip(lines, outs), start=1):
            line_id = ln.get("line_id", ln.get("line_index", i))
            order = ln.get("reading_order", line_id)
            records.append({
                "line_id": int(line_id),
                "reading_order": int(order),
                "bbox": _bbox(ln),
                "text": o["text"],
                "confidence": None if np.isnan(o["confidence"]) else round(float(o["confidence"]), 4),
                "min_token_prob": None if np.isnan(o["min_token_prob"]) else round(float(o["min_token_prob"]), 4),
                "n_tokens": int(o["n_tokens"]),
                "hit_max_tokens": bool(o["hit_max_tokens"]),
                "suspicious": o["suspicious"],
            })
        records.sort(key=lambda r: (r["reading_order"], r["line_id"]))
        return {
            "page_id": page_id,
            "width": int(page_size[0]) if page_size else None,
            "height": int(page_size[1]) if page_size else None,
            "text": "\n".join(r["text"] for r in records),
            "lines": records,
            "seconds": round(elapsed, 3),
        }

    def recognize_metadata_csv(self, csv_path, crop_root=None):
        """File metadata của TV2 (T09: page_id, line_id, crop_path, x1, y1, x2, y2) -> list trang."""
        import pandas as pd
        df = pd.read_csv(csv_path)
        if crop_root is not None:
            df["crop_path"] = [str(Path(crop_root) / Path(p).name) for p in df["crop_path"]]
        if "page_id" not in df.columns:
            df["page_id"] = Path(csv_path).stem
        pages = []
        for page_id, part in df.groupby("page_id", sort=False):
            lines = part.to_dict(orient="records")
            pages.append(self.recognize_page(lines, page_id=str(page_id)))
        return pages

    # ---------- xuất JSON ----------
    def wrap_document(self, pages, document_id=None):
        return {
            "schema_version": SCHEMA_VERSION,
            "document_id": document_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": self.model_info(),
            "pages": pages,
        }

    @staticmethod
    def save_json(document, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(document, f, ensure_ascii=False, indent=2)
        return path


def validate_document(doc):
    """Kiểm tra nhanh cấu trúc JSON (dùng trong test và khi nhận từ module khác)."""
    assert doc["schema_version"] == SCHEMA_VERSION
    assert isinstance(doc["pages"], list)
    for page in doc["pages"]:
        orders = [ln["reading_order"] for ln in page["lines"]]
        assert orders == sorted(orders), "Dòng chưa xếp theo reading_order"
        assert page["text"] == "\n".join(ln["text"] for ln in page["lines"])
        for ln in page["lines"]:
            for key in ("line_id", "reading_order", "bbox", "text", "confidence", "suspicious"):
                assert key in ln, f"Thiếu trường {key}"
            if ln["bbox"] is not None:
                x1, y1, x2, y2 = ln["bbox"]
                assert x2 > x1 and y2 > y1, f"bbox sai: {ln['bbox']}"
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Nhận dạng ảnh dòng chữ viết tay tiếng Việt (TrOCR) -> JSON")
    ap.add_argument("--checkpoint", help="Thư mục checkpoint (vd checkpoints/t08/base_v1/best)")
    ap.add_argument("--selection", help="File selected_*.json (thay cho --checkpoint)")
    ap.add_argument("--root", default=None, help="Thư mục gốc dự án, để hiểu đường dẫn tương đối trong --selection")
    ap.add_argument("--metadata", help="CSV metadata crop của TV2")
    ap.add_argument("--images", nargs="*", help="Danh sách file ảnh dòng (theo thứ tự đọc)")
    ap.add_argument("--out", required=True, help="File JSON đầu ra")
    ap.add_argument("--num-beams", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    extra = {"batch_size": args.batch_size}
    if args.num_beams is not None:
        extra["num_beams"] = args.num_beams
    if args.selection:
        rec = LineRecognizer.from_selection(args.selection, root=args.root, **extra)
    elif args.checkpoint:
        rec = LineRecognizer(args.checkpoint, **extra)
    else:
        ap.error("Cần --checkpoint hoặc --selection")

    if args.metadata:
        pages = rec.recognize_metadata_csv(args.metadata)
        doc_id = Path(args.metadata).stem
    elif args.images:
        lines = [{"line_id": i, "reading_order": i, "crop_path": p} for i, p in enumerate(args.images, 1)]
        pages = [rec.recognize_page(lines, page_id="page_1")]
        doc_id = "images"
    else:
        ap.error("Cần --metadata hoặc --images")

    doc = rec.wrap_document(pages, document_id=doc_id)
    validate_document(doc)
    rec.save_json(doc, args.out)
    n = sum(len(p["lines"]) for p in pages)
    print(f"Đã nhận dạng {n} dòng trên {len(pages)} trang -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
