"""
trocr_finetune.py
=================
Công cụ fine-tune và đánh giá TrOCR cho dự án OCR chữ viết tay tiếng Việt (TV1).

Dùng chung cho các task: T02 (baseline), T08 (fine-tune Base), T14 (so sánh
Small/Base, beam search), T17 (out-of-fold), T21 (augmentation), T25 (confidence),
T27 (đánh giá cuối).

Phụ thuộc module có sẵn `recognition_utils.py` (đặt cùng thư mục src/):
    - load_trocr, load_image, normalize_text, set_seed
    - compute_aligned_loss  (loss đã sửa lỗi dịch nhãn ở T01)

Nguyên tắc:
    - Loss luôn dùng `recognition_utils.compute_aligned_loss`, KHÔNG dùng
      `outputs.loss` của Transformers (bị dịch nhãn thêm 1 vị trí ở bản 4.57).
    - Chọn checkpoint theo validation. Tập test không được dùng trong module
      này trừ khi notebook chủ động truyền vào để đánh giá cuối (T27).
"""

MODULE_VERSION = "1.1.0"   # 1.1.0: theo dõi ký tự thay thế U+FFFD

import json
import math
import random
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

import recognition_utils as ru


# ======================================================================
# 1. CHỈ SỐ ĐÁNH GIÁ
# ======================================================================

def strip_diacritics(text):
    """Bỏ dấu tiếng Việt: 'Đường phố' -> 'Duong pho'.

    Dùng để tách lỗi do dấu khỏi lỗi do nhận sai chữ cái.
    """
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("đ", "d").replace("Đ", "D")
    return unicodedata.normalize("NFC", text)


def _safe_cer(ref, pred):
    return float(jiwer_cer(ref, pred)) if ref else float(len(pred) > 0)


def _safe_wer(ref, pred):
    return float(jiwer_wer(ref, pred)) if ref.strip() else float(len(pred.strip()) > 0)


def compute_all_metrics(references, predictions):
    """CER/WER mức corpus (như T01) + CER/WER bỏ dấu + exact match."""
    assert len(references) == len(predictions) > 0

    refs = [ru.normalize_text(t) for t in references]
    preds = [ru.normalize_text(t) for t in predictions]

    refs_nd = [strip_diacritics(t) for t in refs]
    preds_nd = [strip_diacritics(t) for t in preds]

    return {
        "samples": len(refs),
        "CER": float(jiwer_cer(refs, preds)),
        "WER": float(jiwer_wer(refs, preds)),
        "CER_no_diacritics": float(jiwer_cer(refs_nd, preds_nd)),
        "WER_no_diacritics": float(jiwer_wer(refs_nd, preds_nd)),
        "exact_match": float(np.mean([r == p for r, p in zip(refs, preds)])),
        # Ký tự U+FFFD xuất hiện khi decoder sinh mảnh byte không ghép được (xem T01)
        "replacement_chars": int(sum(p.count("\ufffd") for p in preds)),
        "lines_with_replacement": float(np.mean(["\ufffd" in p for p in preds])),
    }


def add_sample_metrics(pred_df):
    """Thêm CER/WER từng mẫu vào DataFrame dự đoán (cột reference, prediction)."""
    df = pred_df.copy()
    df["cer"] = [_safe_cer(r, p) for r, p in zip(df["reference"], df["prediction"])]
    df["wer"] = [_safe_wer(r, p) for r, p in zip(df["reference"], df["prediction"])]
    df["cer_no_diacritics"] = [
        _safe_cer(strip_diacritics(r), strip_diacritics(p))
        for r, p in zip(df["reference"], df["prediction"])
    ]
    df["exact_match"] = df["reference"] == df["prediction"]
    df["replacement_chars"] = df["prediction"].str.count("\ufffd")
    return df


# ======================================================================
# 2. AUGMENTATION NHẸ (T21) — chỉ áp dụng cho tập train
# ======================================================================

class LightAugment:
    """Biến đổi nhẹ, không làm mất dấu tiếng Việt.

    - xoay nhỏ (±max_rotation độ)
    - thêm lề ngẫu nhiên (mô phỏng crop từ detector T09 có padding)
    - làm mờ nhẹ
    - đổi độ sáng / tương phản
    """

    def __init__(
        self,
        max_rotation=2.0,
        p_rotation=0.5,
        p_padding=0.5,
        max_pad_ratio=0.15,
        p_blur=0.3,
        max_blur_radius=1.0,
        p_color=0.5,
        color_range=(0.75, 1.25),
    ):
        self.max_rotation = max_rotation
        self.p_rotation = p_rotation
        self.p_padding = p_padding
        self.max_pad_ratio = max_pad_ratio
        self.p_blur = p_blur
        self.max_blur_radius = max_blur_radius
        self.p_color = p_color
        self.color_range = color_range

    def to_dict(self):
        return dict(self.__dict__)

    @staticmethod
    def _background(image):
        # Màu nền = trung vị 4 góc ảnh (giấy thường không trắng tuyệt đối)
        arr = np.asarray(image)
        corners = np.concatenate([
            arr[:5, :5].reshape(-1, 3), arr[:5, -5:].reshape(-1, 3),
            arr[-5:, :5].reshape(-1, 3), arr[-5:, -5:].reshape(-1, 3),
        ])
        return tuple(int(v) for v in np.median(corners, axis=0))

    def __call__(self, image):
        image = image.convert("RGB")
        bg = self._background(image)

        if random.random() < self.p_rotation:
            angle = random.uniform(-self.max_rotation, self.max_rotation)
            image = image.rotate(
                angle, resample=Image.BICUBIC, expand=True, fillcolor=bg
            )

        if random.random() < self.p_padding:
            w, h = image.size
            pad_y = int(h * self.max_pad_ratio)
            pad_x = int(h * self.max_pad_ratio)  # theo chiều cao để cân đối
            left, right = random.randint(0, pad_x), random.randint(0, pad_x)
            top, bottom = random.randint(0, pad_y), random.randint(0, pad_y)
            canvas = Image.new("RGB", (w + left + right, h + top + bottom), bg)
            canvas.paste(image, (left, top))
            image = canvas

        if random.random() < self.p_blur:
            image = image.filter(
                ImageFilter.GaussianBlur(random.uniform(0.2, self.max_blur_radius))
            )

        if random.random() < self.p_color:
            lo, hi = self.color_range
            image = ImageEnhance.Brightness(image).enhance(random.uniform(lo, hi))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(lo, hi))

        return image


# ======================================================================
# 3. DATASET VÀ DATALOADER
# ======================================================================

class LineOCRDataset(Dataset):
    """Ảnh dòng + nhãn. Nhãn được pad động trong collate (nhanh hơn pad 128)."""

    def __init__(self, dataset_hf, dataframe, processor,
                 max_target_length=128, augment=None, with_labels=True):
        self.dataset_hf = dataset_hf
        self.df = dataframe.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length
        self.augment = augment
        self.with_labels = with_labels
        assert not self.df.empty

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image = ru.load_image(self.dataset_hf, row)
        if self.augment is not None:
            image = self.augment(image)

        pixel_values = self.processor(
            images=image, return_tensors="pt"
        ).pixel_values.squeeze(0)

        item = {"pixel_values": pixel_values, "index": index}

        if self.with_labels:
            ids = self.processor.tokenizer(
                ru.normalize_text(row["text"]),
                truncation=True,
                max_length=self.max_target_length,
            ).input_ids
            item["labels"] = torch.tensor(ids, dtype=torch.long)
        return item


def collate_batch(items):
    batch = {
        "pixel_values": torch.stack([it["pixel_values"] for it in items]),
        "index": torch.tensor([it["index"] for it in items], dtype=torch.long),
    }
    if "labels" in items[0]:
        max_len = max(len(it["labels"]) for it in items)
        labels = torch.full((len(items), max_len), -100, dtype=torch.long)
        for i, it in enumerate(items):
            labels[i, : len(it["labels"])] = it["labels"]
        batch["labels"] = labels
    return batch


def _worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, batch_size, shuffle, seed=42, num_workers=2):
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        collate_fn=collate_batch,
        worker_init_fn=_worker_init_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, generator


def check_label_lengths(dataframe, tokenizer, max_target_length):
    """Đếm số nhãn vượt giới hạn với tokenizer hiện tại (Small/Base khác nhau)."""
    lengths = [
        len(tokenizer(ru.normalize_text(t)).input_ids) for t in dataframe["text"]
    ]
    lengths = np.array(lengths)
    return {
        "samples": int(len(lengths)),
        "mean_tokens": float(lengths.mean()),
        "max_tokens": int(lengths.max()),
        "over_limit": int((lengths > max_target_length).sum()),
    }


def tokenizer_roundtrip(dataframe, tokenizer, n=20, seed=42):
    """Encode -> decode lại có giữ nguyên văn bản tiếng Việt không."""
    sample = dataframe.sample(n=min(n, len(dataframe)), random_state=seed)
    rows = []
    for text in sample["text"]:
        text = ru.normalize_text(text)
        ids = tokenizer(text).input_ids
        back = ru.normalize_text(tokenizer.decode(ids, skip_special_tokens=True))
        rows.append({
            "text": text,
            "num_tokens": len(ids),
            "decoded": back,
            "roundtrip_ok": back == text,
        })
    return pd.DataFrame(rows)


# ======================================================================
# 4. AMP / THIẾT BỊ
# ======================================================================

def pick_amp_dtype(device):
    """bf16 nếu GPU hỗ trợ (A100/L4), ngược lại fp16 (T4)."""
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _autocast(device, amp_dtype):
    return torch.autocast(
        device_type=device.type,
        dtype=amp_dtype if amp_dtype is not None else torch.float32,
        enabled=amp_dtype is not None,
    )


# ======================================================================
# 5. HUẤN LUYỆN
# ======================================================================

def build_optimizer(model, learning_rate, weight_decay=0.01):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


def build_scheduler(optimizer, total_steps, warmup_steps, kind="cosine"):
    from transformers import (
        get_cosine_schedule_with_warmup,
        get_linear_schedule_with_warmup,
    )
    fn = get_cosine_schedule_with_warmup if kind == "cosine" else get_linear_schedule_with_warmup
    return fn(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device,
                    amp_dtype=None, grad_accum_steps=1, max_grad_norm=1.0,
                    epoch=1, global_step=0, log_every=50, step_log_path=None,
                    max_batches=None):
    """Một epoch với aligned loss + gradient accumulation + AMP."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss, total_tokens = 0.0, 0
    optimizer_steps, skipped = 0, 0
    grad_norm = float("nan")
    step_logs = []
    start = time.time()

    n_batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    progress = tqdm(loader, total=n_batches, desc=f"Epoch {epoch}", leave=False)

    for i, batch in enumerate(progress):
        if max_batches is not None and i >= max_batches:
            break

        batch = {
            "pixel_values": batch["pixel_values"].to(device, non_blocking=True),
            "labels": batch["labels"].to(device, non_blocking=True),
        }
        with _autocast(device, amp_dtype):
            loss = ru.compute_aligned_loss(model, batch)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Loss không hợp lệ ({loss.item()}) tại epoch {epoch}, batch {i}. "
                "Thử giảm learning rate hoặc tắt AMP."
            )

        scaler.scale(loss / grad_accum_steps).backward()

        n_tok = int((batch["labels"] != -100).sum().item())
        total_loss += loss.item() * n_tok
        total_tokens += n_tok

        is_last = (i + 1) == n_batches
        if (i + 1) % grad_accum_steps == 0 or is_last:
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # GradScaler bỏ qua bước nếu gradient inf/nan (chỉ xảy ra với fp16)
            if scaler.is_enabled() and scaler.get_scale() < scale_before:
                skipped += 1
            else:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            global_step += 1

            if log_every and global_step % log_every == 0:
                elapsed = time.time() - start
                rec = {
                    "global_step": global_step,
                    "epoch": epoch,
                    "lr": scheduler.get_last_lr()[0],
                    "loss": loss.item(),
                    "running_loss": total_loss / max(total_tokens, 1),
                    "grad_norm": grad_norm,
                    "sec_per_batch": elapsed / (i + 1),
                }
                step_logs.append(rec)
                progress.set_postfix(loss=f"{rec['running_loss']:.4f}", lr=f"{rec['lr']:.2e}")

    if step_log_path is not None and step_logs:
        step_log_path = Path(step_log_path)
        pd.DataFrame(step_logs).to_csv(
            step_log_path, mode="a", index=False,
            header=not step_log_path.exists(),
        )

    return {
        "train_loss": total_loss / max(total_tokens, 1),
        "global_step": global_step,
        "optimizer_steps": optimizer_steps,
        "skipped_steps": skipped,
        "seconds": time.time() - start,
        "last_grad_norm": grad_norm,
    }


@torch.no_grad()
def validation_loss(model, loader, device, amp_dtype=None, max_batches=None):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {
            "pixel_values": batch["pixel_values"].to(device, non_blocking=True),
            "labels": batch["labels"].to(device, non_blocking=True),
        }
        with _autocast(device, amp_dtype):
            loss = ru.compute_aligned_loss(model, batch)
        n_tok = int((batch["labels"] != -100).sum().item())
        total_loss += loss.item() * n_tok
        total_tokens += n_tok
    return total_loss / max(total_tokens, 1)


# ======================================================================
# 6. NHẬN DẠNG (INFERENCE)
# ======================================================================

@torch.inference_mode()
def generate_texts(model, processor, pixel_values, num_beams=1,
                   max_new_tokens=128, amp_dtype=None, with_scores=True):
    """Sinh văn bản cho một batch pixel_values.

    Trả về list dict: text, n_tokens, hit_max_tokens, confidence, min_token_prob.
    confidence = exp(trung bình log-prob các token)  (greedy)
               = exp(sequences_scores)              (beam search, đã chuẩn hóa độ dài)
    """
    model.eval()
    device = next(model.parameters()).device
    pixel_values = pixel_values.to(device)

    # Bật KV-cache cho decoder khi suy luận để tránh tính lại toàn bộ token trước đó
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if hasattr(model.config, "decoder") and hasattr(model.config.decoder, "use_cache"):
        model.config.decoder.use_cache = True

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=with_scores,
    )
    if num_beams > 1:
        gen_kwargs["early_stopping"] = True

    with _autocast(device, amp_dtype):
        out = model.generate(pixel_values, **gen_kwargs)

    sequences = out.sequences
    texts = processor.batch_decode(sequences, skip_special_tokens=True)

    gen = sequences[:, 1:]  # bỏ decoder_start
    eos_id = model.generation_config.eos_token_id
    eos_ids = eos_id if isinstance(eos_id, (list, tuple)) else [eos_id]

    # số token thực (tính cả EOS, bỏ pad sau EOS)
    n_tokens = []
    for row in gen.tolist():
        n = len(row)
        for j, t in enumerate(row):
            if t in eos_ids:
                n = j + 1
                break
        n_tokens.append(n)

    conf = [float("nan")] * len(texts)
    min_prob = [float("nan")] * len(texts)
    if with_scores and out.scores is not None:
        if num_beams == 1:
            trans = model.compute_transition_scores(
                sequences, out.scores, normalize_logits=True
            ).float().cpu()
            for b, n in enumerate(n_tokens):
                lp = trans[b, :n]
                lp = lp[torch.isfinite(lp)]
                if len(lp):
                    conf[b] = float(torch.exp(lp.mean()))
                    min_prob[b] = float(torch.exp(lp.min()))
        elif getattr(out, "sequences_scores", None) is not None:
            conf = torch.exp(out.sequences_scores.float()).cpu().tolist()

    results = []
    for b, text in enumerate(texts):
        has_eos = any(t in eos_ids for t in gen[b].tolist())
        results.append({
            "text": ru.normalize_text(text),
            "n_tokens": n_tokens[b],
            "hit_max_tokens": (not has_eos) and n_tokens[b] >= max_new_tokens,
            "confidence": conf[b],
            "min_token_prob": min_prob[b],
        })
    return results


def recognize_images(model, processor, images, batch_size=8, num_beams=1,
                     max_new_tokens=128, amp_dtype=None, bucket_by_width=True):
    """Nhận dạng danh sách ảnh PIL (dùng cho T11 / pipeline T15).

    Khi bucket_by_width=True và có nhiều dòng hơn batch_size, các ảnh được gom
    theo tỷ lệ rộng/cao tương đồng để giảm đệm/chờ giữa dòng ngắn và dòng dài,
    sau đó trả kết quả về đúng thứ tự ban đầu.
    """
    if not images:
        return []

    pil_images = [img.convert("RGB") for img in images]
    n = len(pil_images)
    batch_size = max(1, int(batch_size))

    if bucket_by_width and n > batch_size:
        order = sorted(
            range(n),
            key=lambda i: pil_images[i].width / max(pil_images[i].height, 1),
        )
        ordered_images = [pil_images[i] for i in order]
        ordered_results = []
        for start in range(0, n, batch_size):
            chunk = ordered_images[start:start + batch_size]
            pv = processor(images=chunk, return_tensors="pt").pixel_values
            ordered_results.extend(generate_texts(
                model, processor, pv, num_beams=num_beams,
                max_new_tokens=max_new_tokens, amp_dtype=amp_dtype,
            ))
        results = [None] * n
        for idx, res in zip(order, ordered_results):
            results[idx] = res
        return results

    results = []
    for start in range(0, n, batch_size):
        chunk = pil_images[start:start + batch_size]
        pv = processor(images=chunk, return_tensors="pt").pixel_values
        results.extend(generate_texts(
            model, processor, pv, num_beams=num_beams,
            max_new_tokens=max_new_tokens, amp_dtype=amp_dtype,
        ))
    return results


def predict_dataframe(model, processor, dataset_hf, dataframe, batch_size=16,
                      num_beams=1, max_new_tokens=128, amp_dtype=None,
                      num_workers=2, desc="Predicting"):
    """Dự đoán cho các dòng trong manifest; trả DataFrame có metric từng mẫu."""
    df = dataframe.reset_index(drop=True)
    ds = LineOCRDataset(dataset_hf, df, processor, with_labels=False)
    loader, _ = make_loader(ds, batch_size, shuffle=False, num_workers=num_workers)

    records = []
    for batch in tqdm(loader, desc=desc, leave=False):
        outs = generate_texts(
            model, processor, batch["pixel_values"], num_beams=num_beams,
            max_new_tokens=max_new_tokens, amp_dtype=amp_dtype,
        )
        for idx, o in zip(batch["index"].tolist(), outs):
            row = df.iloc[idx]
            records.append({
                "source_split": row["source_split"],
                "source_index": int(row["source_index"]),
                "writer_id": str(row["writer_id"]),
                "split": row["split"],
                "reference": ru.normalize_text(row["text"]),
                "prediction": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_tokens": o["hit_max_tokens"],
                "confidence": o["confidence"],
                "min_token_prob": o["min_token_prob"],
            })

    pred_df = pd.DataFrame(records)
    assert len(pred_df) == len(df), "Số dự đoán không khớp số mẫu!"
    return add_sample_metrics(pred_df)


def evaluate(model, processor, dataset_hf, dataframe, **kwargs):
    """Trả (pred_df, metrics). metrics gồm CER/WER, bỏ dấu, exact match, lặp vô hạn."""
    pred_df = predict_dataframe(model, processor, dataset_hf, dataframe, **kwargs)
    metrics = compute_all_metrics(pred_df["reference"], pred_df["prediction"])
    metrics["hit_max_tokens_rate"] = float(pred_df["hit_max_tokens"].mean())
    metrics["mean_confidence"] = float(pred_df["confidence"].mean())
    return pred_df, metrics


# ======================================================================
# 7. CHECKPOINT (lưu an toàn + resume khi Colab ngắt)
# ======================================================================

def _swap_dir(tmp_dir, final_dir):
    """Thay final_dir bằng tmp_dir; không để mất checkpoint cũ nếu bị ngắt giữa chừng."""
    tmp_dir, final_dir = Path(tmp_dir), Path(final_dir)
    old_dir = final_dir.with_name(final_dir.name + "_old")
    if old_dir.exists():
        shutil.rmtree(old_dir)
    if final_dir.exists():
        final_dir.rename(old_dir)
    tmp_dir.rename(final_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir)


def save_model_dir(model, processor, out_dir, extra_json=None):
    out_dir = Path(out_dir)
    tmp_dir = out_dir.with_name(out_dir.name + "_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    model.save_pretrained(tmp_dir)
    processor.save_pretrained(tmp_dir)
    if extra_json:
        for name, obj in extra_json.items():
            with open(tmp_dir / name, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    _swap_dir(tmp_dir, out_dir)
    return out_dir


def save_training_state(last_dir, model, processor, optimizer, scheduler, scaler, state):
    last_dir = Path(last_dir)
    tmp_dir = last_dir.with_name(last_dir.name + "_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    model.save_pretrained(tmp_dir)
    processor.save_pretrained(tmp_dir)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "state": state,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        },
        tmp_dir / "trainer_state.pt",
    )
    _swap_dir(tmp_dir, last_dir)


def has_training_state(last_dir):
    return (Path(last_dir) / "trainer_state.pt").exists()


def load_training_state(last_dir, optimizer, scheduler, scaler):
    ckpt = torch.load(Path(last_dir) / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    rng = ckpt.get("rng", {})
    try:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
    except Exception as exc:  # không chặn resume chỉ vì RNG
        print("Cảnh báo: không khôi phục được RNG:", exc)
    return ckpt["state"]


# ======================================================================
# 8. VÒNG HUẤN LUYỆN ĐẦY ĐỦ
# ======================================================================

DEFAULT_CONFIG = {
    "model_name": "microsoft/trocr-base-handwritten",
    "seed": 42,
    "epochs": 12,
    "batch_size": 8,
    "eval_batch_size": 16,
    "grad_accum_steps": 2,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.05,
    "scheduler": "cosine",
    "max_grad_norm": 1.0,
    "use_amp": True,
    "max_target_length": 128,
    "max_new_tokens": 128,
    "augment": False,
    "num_workers": 2,
    "patience": 3,
    "val_cer_samples": 300,
    "gradient_checkpointing": False,
    "log_every": 50,
    "max_batches_per_epoch": None,   # chỉ dùng để chạy thử
    "max_val_loss_batches": None,    # chỉ dùng để chạy thử
}

# Các khóa không được đổi khi resume (đổi = thí nghiệm khác, phải đặt RUN_NAME mới)
_IMMUTABLE_KEYS = [
    "model_name", "seed", "batch_size", "grad_accum_steps", "learning_rate",
    "weight_decay", "warmup_ratio", "scheduler", "max_target_length", "augment",
    "epochs",
]


def _check_config_compatible(saved, current):
    diffs = {
        k: (saved.get(k), current.get(k))
        for k in _IMMUTABLE_KEYS
        if saved.get(k) != current.get(k)
    }
    if diffs:
        raise ValueError(
            "Cấu hình khác với lần chạy trước trong cùng thư mục run, không thể resume:\n"
            + "\n".join(f"  {k}: đã lưu={a!r} | hiện tại={b!r}" for k, (a, b) in diffs.items())
            + "\nHãy đặt RUN_NAME mới hoặc giữ nguyên cấu hình."
        )


def train_model(config, dataset_hf, train_df, val_df, run_dir,
                device=None, resume=True, log_fn=print):
    """Fine-tune TrOCR, chọn checkpoint tốt nhất theo CER trên validation.

    Thư mục run_dir sau khi chạy:
        config.json, history.csv, step_log.csv, history.png
        best/   (model + processor + best_metrics.json + val_subset_predictions.csv)
        last/   (model + processor + trainer_state.pt để resume)
    """
    cfg = {**DEFAULT_CONFIG, **config}
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_dir, best_dir = run_dir / "last", run_dir / "best"
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Kiểm tra chống rò rỉ dữ liệu ---
    assert not train_df.empty and not val_df.empty
    assert not (set(train_df["writer_id"]) & set(val_df["writer_id"])), "Writer trùng train/val!"
    assert not train_df["split"].eq("test").any(), "Không được train trên test!"
    assert not val_df["split"].eq("test").any(), "Không được chọn checkpoint bằng test!"

    # --- Cấu hình ---
    config_path = run_dir / "config.json"
    resuming = resume and has_training_state(last_dir)
    if resuming and config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            _check_config_compatible(json.load(f), cfg)

    amp_dtype = pick_amp_dtype(device) if cfg["use_amp"] else None
    cfg_to_save = {
        **cfg,
        "module_version": MODULE_VERSION,
        "amp_dtype": str(amp_dtype),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "train_writers": int(train_df["writer_id"].nunique()),
        "val_writers": int(val_df["writer_id"].nunique()),
        "loss_function": "recognition_utils.compute_aligned_loss",
        "selection_metric": "val_subset_CER (greedy)",
        "test_used": False,
    }
    if cfg["augment"]:
        cfg_to_save["augment_params"] = LightAugment().to_dict()
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg_to_save, f, ensure_ascii=False, indent=2, default=str)

    ru.set_seed(cfg["seed"])

    # --- Mô hình ---
    source = str(last_dir) if resuming else cfg["model_name"]
    processor, model = ru.load_trocr(model_name=source, device=device)
    model.float()
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    log_fn(f"Nạp mô hình từ: {source}")

    # --- Dữ liệu ---
    augment = LightAugment() if cfg["augment"] else None
    train_ds = LineOCRDataset(dataset_hf, train_df, processor, cfg["max_target_length"], augment)
    val_ds = LineOCRDataset(dataset_hf, val_df, processor, cfg["max_target_length"])
    train_loader, train_gen = make_loader(
        train_ds, cfg["batch_size"], shuffle=True, seed=cfg["seed"], num_workers=cfg["num_workers"]
    )
    val_loader, _ = make_loader(
        val_ds, cfg["eval_batch_size"], shuffle=False, num_workers=cfg["num_workers"]
    )
    val_subset = val_df.sample(
        n=min(cfg["val_cer_samples"], len(val_df)), random_state=cfg["seed"]
    ).reset_index(drop=True)
    val_subset.to_csv(run_dir / "val_subset_manifest.csv", index=False, encoding="utf-8-sig")

    batches_per_epoch = len(train_loader)
    if cfg["max_batches_per_epoch"]:
        batches_per_epoch = min(batches_per_epoch, cfg["max_batches_per_epoch"])
    steps_per_epoch = math.ceil(batches_per_epoch / cfg["grad_accum_steps"])
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])

    optimizer = build_optimizer(model, cfg["learning_rate"], cfg["weight_decay"])
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps, cfg["scheduler"])
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    state = {
        "epoch": 0, "global_step": 0, "best_cer": float("inf"), "best_epoch": None,
        "epochs_without_improvement": 0, "history": [], "stopped_early": False,
    }
    if resuming:
        state = load_training_state(last_dir, optimizer, scheduler, scaler)
        log_fn(f"RESUME từ epoch {state['epoch']} | step {state['global_step']} | "
               f"best CER {state['best_cer']:.4f} (epoch {state['best_epoch']})")

    log_fn(f"Train {len(train_df)} mẫu | Val {len(val_df)} mẫu | "
           f"val CER subset {len(val_subset)} mẫu")
    log_fn(f"Batch {cfg['batch_size']} x accum {cfg['grad_accum_steps']} = "
           f"{cfg['batch_size'] * cfg['grad_accum_steps']} | "
           f"{steps_per_epoch} step/epoch | tổng {total_steps} step | warmup {warmup_steps}")
    log_fn(f"AMP: {amp_dtype} | Augment: {cfg['augment']} | Thiết bị: {device}")

    if state.get("stopped_early") or state["epoch"] >= cfg["epochs"]:
        log_fn("Run này đã hoàn tất trước đó. Không huấn luyện thêm.")

    while state["epoch"] < cfg["epochs"] and not state.get("stopped_early"):
        epoch = state["epoch"] + 1
        epoch_start = time.time()

        # Thứ tự xáo trộn chỉ phụ thuộc (seed, epoch) -> resume tái lập được
        train_gen.manual_seed(cfg["seed"] + epoch)

        tr = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device,
            amp_dtype=amp_dtype, grad_accum_steps=cfg["grad_accum_steps"],
            max_grad_norm=cfg["max_grad_norm"], epoch=epoch,
            global_step=state["global_step"], log_every=cfg["log_every"],
            step_log_path=run_dir / "step_log.csv",
            max_batches=cfg["max_batches_per_epoch"],
        )
        state["global_step"] = tr["global_step"]

        v_loss = validation_loss(
            model, val_loader, device, amp_dtype, max_batches=cfg["max_val_loss_batches"]
        )
        sub_df, sub_metrics = evaluate(
            model, processor, dataset_hf, val_subset,
            batch_size=cfg["eval_batch_size"], num_beams=1,
            max_new_tokens=cfg["max_new_tokens"], amp_dtype=amp_dtype,
            num_workers=cfg["num_workers"], desc="Val CER",
        )

        record = {
            "epoch": epoch,
            "global_step": state["global_step"],
            "lr": scheduler.get_last_lr()[0],
            "train_loss": tr["train_loss"],
            "val_loss": v_loss,
            "val_CER": sub_metrics["CER"],
            "val_WER": sub_metrics["WER"],
            "val_CER_no_diacritics": sub_metrics["CER_no_diacritics"],
            "val_hit_max_tokens_rate": sub_metrics["hit_max_tokens_rate"],
            "val_replacement_chars": sub_metrics["replacement_chars"],
            "val_lines_with_replacement": sub_metrics["lines_with_replacement"],
            "skipped_steps": tr["skipped_steps"],
            "train_minutes": tr["seconds"] / 60,
        }

        improved = sub_metrics["CER"] < state["best_cer"] - 1e-6
        if improved:
            state["best_cer"] = sub_metrics["CER"]
            state["best_epoch"] = epoch
            state["epochs_without_improvement"] = 0
            save_model_dir(
                model, processor, best_dir,
                extra_json={"best_metrics.json": {**record, **{
                    f"subset_{k}": v for k, v in sub_metrics.items()}}},
            )
            sub_df.to_csv(best_dir / "val_subset_predictions.csv",
                          index=False, encoding="utf-8-sig")
        else:
            state["epochs_without_improvement"] += 1

        record["is_best"] = improved
        record["epoch_minutes"] = (time.time() - epoch_start) / 60
        state["history"].append(record)
        state["epoch"] = epoch
        if state["epochs_without_improvement"] >= cfg["patience"]:
            state["stopped_early"] = True

        save_training_state(last_dir, model, processor, optimizer, scheduler, scaler, state)
        hist_df = pd.DataFrame(state["history"])
        hist_df.to_csv(run_dir / "history.csv", index=False)
        try:
            plot_history(hist_df, run_dir / "history.png", show=False)
        except Exception as exc:
            log_fn(f"(Không vẽ được biểu đồ: {exc})")

        remaining = cfg["epochs"] - epoch
        eta = remaining * record["epoch_minutes"]
        log_fn(
            f"Epoch {epoch:02d}/{cfg['epochs']} | train_loss {tr['train_loss']:.4f} | "
            f"val_loss {v_loss:.4f} | val CER {sub_metrics['CER'] * 100:.2f}% | "
            f"WER {sub_metrics['WER'] * 100:.2f}% | CER bỏ dấu "
            f"{sub_metrics['CER_no_diacritics'] * 100:.2f}% | "
            f"ký tự \ufffd {sub_metrics['replacement_chars']} | "
            f"{'BEST ' if improved else ''}| {record['epoch_minutes']:.1f} phút"
            f" | còn ~{eta:.0f} phút"
        )
        if state["stopped_early"]:
            log_fn(f"Early stopping: {cfg['patience']} epoch không cải thiện.")

    hist_df = pd.DataFrame(state["history"])
    return {
        "history": hist_df,
        "best_dir": best_dir,
        "last_dir": last_dir,
        "best_cer_subset": state["best_cer"],
        "best_epoch": state["best_epoch"],
        "state": state,
        "model": model,
        "processor": processor,
        "amp_dtype": amp_dtype,
    }


# ======================================================================
# 9. BIỂU ĐỒ
# ======================================================================

def plot_history(history_df, out_path=None, show=True):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    ax.plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train loss")
    ax.plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Val loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Loss (aligned CE)")
    ax.grid(alpha=0.3); ax.legend()

    ax = axes[1]
    ax.plot(history_df["epoch"], history_df["val_CER"] * 100, marker="o", label="CER")
    ax.plot(history_df["epoch"], history_df["val_WER"] * 100, marker="s", label="WER")
    ax.plot(history_df["epoch"], history_df["val_CER_no_diacritics"] * 100,
            marker="^", label="CER bỏ dấu")
    ax.set_xlabel("Epoch"); ax.set_ylabel("%"); ax.set_title("Validation subset")
    ax.grid(alpha=0.3); ax.legend()

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
