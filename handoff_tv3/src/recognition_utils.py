"""
recognition_utils.py — module dùng chung cho nhận dạng chữ viết tay tiếng Việt (TV1)

Phiên bản 3.0.0 (T01 hoàn chỉnh):
  - Gộp 2 bản vá của T01 vào file sạch (không còn vá bằng notebook):
      * load_trocr giữ decoder_start_token_id = 2 theo checkpoint gốc
      * compute_aligned_loss / validate_loss thay cho outputs.loss
  - load_trocr đặt model.loss_type = "ForMaskedLM" để outputs.loss của
    Transformers 4.5x cũng KHÔNG dịch nhãn thêm 1 vị trí (chốt chặn an toàn).
  - validate_loss khôi phục lại chế độ train/eval sau khi chạy.
"""

RECOGNITION_UTILS_VERSION = "3.0.0"


import random
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from datasets import load_dataset, Image as HFImage
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel
)
from torch.utils.data import Dataset
from jiwer import cer, wer
from tqdm.auto import tqdm


MODEL_NAME = "microsoft/trocr-base-handwritten"


# ==========================================
# 1. CỐ ĐỊNH RANDOM SEED
# ==========================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. CHUẨN HÓA VĂN BẢN
# ==========================================

def normalize_text(text):

    return unicodedata.normalize(
        "NFC", str(text)
    ).strip()


# ==========================================
# 3. NẠP DATASET VÀ MANIFEST DÙNG CHUNG
# ==========================================

def load_shared_data(root):

    root = Path(root)

    data_dir = (
        root / "datasets/UIT_HWDB_bucket/data"
    )

    shared_dir = root / "data/shared"

    train_files = sorted(
        data_dir.glob("train-*.parquet")
    )

    test_files = sorted(
        data_dir.glob("test-*.parquet")
    )

    assert len(train_files) == 8, (
        "Thiếu Train Parquet"
    )

    assert len(test_files) == 1, (
        "Thiếu Test Parquet"
    )

    dataset = load_dataset(
        "parquet",
        data_files={
            "train": [
                str(p) for p in train_files
            ],
            "test": [
                str(p) for p in test_files
            ]
        },
        cache_dir="/content/hf_dataset_cache"
    )

    dataset = dataset.cast_column(
        "image",
        HFImage()
    )

    assert len(dataset["train"]) == 8141
    assert len(dataset["test"]) == 232

    manifest = pd.read_csv(
        shared_dir / "manifest_lines.csv",
        dtype={
            "writer_id": str,
            "image_id": str
        },
        keep_default_na=False
    )

    with open(
        shared_dir / "recognition_data_config.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    assert not manifest.empty

    assert len(manifest) == config[
        "recognition_samples"
    ]

    assert not manifest.duplicated(
        ["source_split", "source_index"]
    ).any()

    assert set(manifest["split"].unique()) == {
        "train", "validation", "test"
    }

    return dataset, manifest


# ==========================================
# 4. ĐỌC ẢNH TỪ DATASET
# ==========================================

def load_image(dataset, row):

    source_split = row["source_split"]
    source_index = int(row["source_index"])

    assert source_split in dataset

    assert 0 <= source_index < len(
        dataset[source_split]
    )

    sample = dataset[source_split][source_index]

    # Xác minh ảnh và nhãn khớp manifest
    assert str(sample["writer_id"]) == str(
        row["writer_id"]
    )

    assert str(sample["image_id"]) == str(
        row["image_id"]
    )

    assert normalize_text(
        sample["text"]
    ) == normalize_text(
        row["text"]
    )

    return sample["image"].convert("RGB")


# ==========================================
# 5. NẠP MÔ HÌNH TrOCR
# ==========================================

def load_trocr(
    model_name=MODEL_NAME,
    device=None
):

    if device is None:

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    processor = TrOCRProcessor.from_pretrained(
        model_name
    )

    model = (
        VisionEncoderDecoderModel
        .from_pretrained(model_name)
    )

    tokenizer = processor.tokenizer

    # Giữ cấu hình generation của checkpoint gốc
    generation_config = model.generation_config

    start_id = generation_config.decoder_start_token_id

    assert start_id is not None, (
        "Checkpoint thiếu decoder_start_token_id"
    )

    # Sử dụng EOS và PAD gốc nếu có
    eos_id = generation_config.eos_token_id

    if eos_id is None:
        eos_id = tokenizer.eos_token_id

    pad_id = generation_config.pad_token_id

    if pad_id is None:
        pad_id = tokenizer.pad_token_id

    assert eos_id is not None
    assert pad_id is not None

    # Đồng bộ cấu hình training
    model.config.decoder_start_token_id = start_id
    model.config.eos_token_id = eos_id
    model.config.pad_token_id = pad_id

    # Đồng bộ cấu hình inference
    generation_config.decoder_start_token_id = start_id
    generation_config.eos_token_id = eos_id
    generation_config.pad_token_id = pad_id

    # Chốt chặn lỗi loss (T01): loss mặc định "ForCausalLM" dịch nhãn thêm
    # 1 vị trí. "ForMaskedLM" = cross-entropy căn chỉnh, khớp compute_aligned_loss.
    # Thuộc tính này không được lưu vào checkpoint nên phải đặt mỗi lần nạp.
    model.loss_type = "ForMaskedLM"

    model.to(device)

    return processor, model


# ==========================================
# 6. DATASET PHỤC VỤ HUẤN LUYỆN
# ==========================================

class TrOCRDataset(Dataset):

    def __init__(
        self,
        dataset,
        dataframe,
        processor,
        max_target_length=128
    ):

        self.dataset = dataset

        self.df = dataframe.reset_index(
            drop=True
        )

        self.processor = processor

        self.max_target_length = (
            max_target_length
        )

        assert not self.df.empty

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image = load_image(
            self.dataset,
            row
        )

        text = normalize_text(
            row["text"]
        )

        # Xử lý ảnh đầu vào
        pixel_values = self.processor(
            images=image,
            return_tensors="pt"
        ).pixel_values.squeeze(0)

        # Tokenize nhãn văn bản
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=False,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        # Không cho phép cắt mất nhãn
        assert len(labels) == self.max_target_length, (
            "Nhãn vượt giới hạn token"
        )

        # Bỏ qua padding khi tính loss
        labels[
            labels ==
            self.processor.tokenizer.pad_token_id
        ] = -100

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }


# ==========================================
# 7. NHẬN DẠNG THEO BATCH
# ==========================================

@torch.inference_mode()
def predict_batch(
    model,
    processor,
    images,
    max_new_tokens=128,
    num_beams=1
):

    model.eval()

    device = next(
        model.parameters()
    ).device

    pixel_values = processor(
        images=images,
        return_tensors="pt"
    ).pixel_values.to(device)

    generated_ids = model.generate(
        pixel_values,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=False
    )

    predictions = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )

    return [
        normalize_text(text)
        for text in predictions
    ]


# ==========================================
# 8. TÍNH CER VÀ WER
# ==========================================

def compute_metrics(
    references,
    predictions
):

    assert len(references) == len(predictions)
    assert len(references) > 0

    references = [
        normalize_text(text)
        for text in references
    ]

    predictions = [
        normalize_text(text)
        for text in predictions
    ]

    return {
        "samples": len(references),
        "CER": cer(references, predictions),
        "WER": wer(references, predictions)
    }


# ==========================================
# 9. ĐÁNH GIÁ MÔ HÌNH
# ==========================================

def evaluate_model(
    model,
    processor,
    dataset,
    dataframe,
    batch_size=4,
    max_new_tokens=128,
    num_beams=1
):

    assert not dataframe.empty
    assert batch_size > 0

    dataframe = dataframe.reset_index(
        drop=True
    )

    records = []

    for start in tqdm(
        range(0, len(dataframe), batch_size),
        desc="Evaluating"
    ):

        batch = dataframe.iloc[
            start:start + batch_size
        ]

        images = [
            load_image(dataset, row)
            for _, row in batch.iterrows()
        ]

        predictions = predict_batch(
            model,
            processor,
            images,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams
        )

        assert len(predictions) == len(batch)

        for (_, row), pred in zip(
            batch.iterrows(),
            predictions
        ):

            records.append({
                "source_split": row["source_split"],
                "source_index": row["source_index"],
                "writer_id": row["writer_id"],
                "reference": normalize_text(
                    row["text"]
                ),
                "prediction": pred
            })

    result_df = pd.DataFrame(records)

    assert len(result_df) == len(dataframe)

    metrics = compute_metrics(
        result_df["reference"].tolist(),
        result_df["prediction"].tolist()
    )

    return result_df, metrics


# ==========================================
# 10. ALIGNED CROSS ENTROPY LOSS (sửa ở T01)
# ==========================================
# Transformers 4.57: VisionEncoderDecoderModel tính loss bằng ForCausalLMLoss,
# hàm này dịch nhãn thêm 1 vị trí trong khi decoder_input_ids đã được dịch
# phải sẵn -> mô hình học dự đoán token t+2, sinh chuỗi rác khi inference.
# Hàm dưới đây tính cross-entropy căn chỉnh trực tiếp logits[t] <-> labels[t].


def compute_aligned_loss(model, batch):

    labels = batch["labels"]

    decoder_input_ids = (
        model.prepare_decoder_input_ids_from_labels(
            labels=labels
        )
    )

    decoder_attention_mask = (
        decoder_input_ids
        .ne(model.config.pad_token_id)
        .long()
    )

    # Không sử dụng loss mặc định của Transformers
    outputs = model(
        pixel_values=batch["pixel_values"],
        decoder_input_ids=decoder_input_ids,
        decoder_attention_mask=decoder_attention_mask,
        use_cache=False,
        return_dict=True
    )

    logits = outputs.logits

    assert logits.shape[:2] == labels.shape

    loss = F.cross_entropy(
        logits.float().reshape(
            -1, logits.size(-1)
        ),
        labels.reshape(-1),
        ignore_index=-100
    )

    return loss


# ==========================================
# 11. VALIDATION LOSS
# ==========================================

@torch.no_grad()
def validate_loss(model, dataloader):

    was_training = model.training
    model.eval()

    device = next(model.parameters()).device

    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        loss = compute_aligned_loss(
            model,
            batch
        )

        valid_tokens = (
            batch["labels"] != -100
        ).sum().item()

        total_loss += (
            loss.item() * valid_tokens
        )

        total_tokens += valid_tokens

    assert total_tokens > 0

    if was_training:
        model.train()

    return total_loss / total_tokens
