import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HANDOFF_SRC = ROOT / "handoff_tv3" / "src"
if str(HANDOFF_SRC) not in sys.path:
    sys.path.insert(0, str(HANDOFF_SRC))

import trocr_finetune as ft
import recognize_lines as rl


class _DummyModel:
    def __init__(self):
        self.param = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(
            use_cache=False,
            decoder=SimpleNamespace(use_cache=False),
        )
        self.generation_config = SimpleNamespace(eos_token_id=2)
        self.calls = []

    def eval(self):
        return self

    def parameters(self):
        yield self.param

    def generate(self, pixel_values, **kwargs):
        self.calls.append((pixel_values.shape[0], dict(kwargs)))
        batch = pixel_values.shape[0]
        # Mỗi phần tử encode width-proxy từ pixel_values[:, 0, 0, 0] để kiểm tra thứ tự kết quả
        seqs = []
        for i in range(batch):
            marker = int(round(pixel_values[i, 0, 0, 0].item()))
            seqs.append([2, marker, 2])
        return SimpleNamespace(
            sequences=torch.tensor(seqs, dtype=torch.long),
            scores=None,
            sequences_scores=None,
        )


class _DummyProcessor:
    def __call__(self, images, return_tensors="pt"):
        vals = []
        for img in images:
            t = torch.full((3, 4, 4), float(img.width // 10), dtype=torch.float32)
            vals.append(t)
        return SimpleNamespace(pixel_values=torch.stack(vals, dim=0))

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [f"w{int(row[1].item()) * 10}" for row in sequences]


def test_generate_texts_enables_kv_cache():
    model = _DummyModel()
    proc = _DummyProcessor()
    pv = torch.zeros((2, 3, 4, 4))

    outs = ft.generate_texts(model, proc, pv, num_beams=1, max_new_tokens=32, with_scores=False)
    assert len(outs) == 2
    assert model.config.use_cache is True
    assert model.config.decoder.use_cache is True
    assert len(model.calls) == 1
    assert model.calls[0][1]["use_cache"] is True
    assert model.calls[0][1]["max_new_tokens"] == 32
    assert model.calls[0][1]["num_beams"] == 1


def test_recognize_images_buckets_by_width_and_preserves_order():
    model = _DummyModel()
    proc = _DummyProcessor()
    # Tạo 5 ảnh với tỷ lệ rộng/cao xáo trộn; batch_size=2 -> sẽ gom [100, 120], [300, 320], [900]
    widths = [900, 100, 320, 120, 300]
    imgs = [Image.new("RGB", (w, 50), color=(255, 255, 255)) for w in widths]

    outs = ft.recognize_images(
        model, proc, imgs, batch_size=2, num_beams=1, max_new_tokens=64, bucket_by_width=True
    )
    assert [o["text"] for o in outs] == [f"w{w}" for w in widths]
    # Kiểm tra các batch đã gom theo tỷ lệ (2, 2, 1)
    assert [c[0] for c in model.calls] == [2, 2, 1]


def test_recognize_images_empty_returns_empty_list():
    assert ft.recognize_images(_DummyModel(), _DummyProcessor(), []) == []


def test_line_recognizer_per_call_overrides_without_mutating_defaults():
    rec = object.__new__(rl.LineRecognizer)
    rec.model = _DummyModel()
    rec.processor = _DummyProcessor()
    rec.num_beams = 4
    rec.max_new_tokens = 128
    rec.batch_size = 8
    rec.amp_dtype = None
    rec.suspicious_threshold = None
    rec.suspicious_score = "confidence"
    rec.quantized_int8 = False
    rec.checkpoint = "dummy"

    imgs = [Image.new("RGB", (200, 50))]
    rec.recognize_images(imgs, bgr=False, num_beams=1, max_new_tokens=64)
    assert rec.model.calls[-1][1]["num_beams"] == 1
    assert rec.model.calls[-1][1]["max_new_tokens"] == 64
    # Giá trị mặc định không bị thay đổi
    assert rec.num_beams == 4
    assert rec.max_new_tokens == 128

    page = rec.recognize_page(
        [{"line_id": 1, "reading_order": 1, "crop": imgs[0]}],
        page_id="p1",
        bgr=False,
        num_beams=1,
        max_new_tokens=80,
    )
    assert rec.model.calls[-1][1]["num_beams"] == 1
    assert rec.model.calls[-1][1]["max_new_tokens"] == 80
    assert "seconds" in page
    assert rec.model_info()["quantized_int8"] is False
    assert rec.model_info()["batch_size"] == 8
