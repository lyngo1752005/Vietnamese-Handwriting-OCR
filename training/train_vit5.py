"""Fine-tune ViT5 to correct TrOCR text, including explicitly supplied abbreviations.

Example (PowerShell, from the project directory)::

    python training/train_vit5.py --extra-train data/correction/oof_v1/correction_user_examples.csv

Training data must contain ``source`` (OCR text) and ``target`` (correct text).
Additional CSV/JSONL files can provide corrections from a project or domain.
Validation data is never augmented. The new checkpoint is written separately
from the source model and is picked up by the correction API on restart.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "vit5_oof_v1_best"
DEFAULT_DATA = PROJECT_ROOT / "data" / "correction" / "oof_v1"
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "vit5_oof_v2_best"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def read_pairs(path: Path) -> list[dict[str, str]]:
    """Read CSV or JSONL rows and validate their source/target fields."""
    rows: list[dict[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as stream:
            raw_rows = (json.loads(line) for line in stream if line.strip())
            for row in raw_rows:
                source, target = normalize(str(row.get("source", ""))), normalize(
                    str(row.get("target", ""))
                )
                if source and target:
                    rows.append({"source": source, "target": target})
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                source, target = normalize(row.get("source", "")), normalize(
                    row.get("target", "")
                )
                if source and target:
                    rows.append({"source": source, "target": target})

    if not rows:
        raise ValueError(f"No usable source/target rows found in {path}")
    return rows


def parse_abbreviations(items: list[str]) -> list[tuple[str, str]]:
    mappings = []
    seen = set()
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid abbreviation {item!r}; expected SHORT=Expansion")
        short, expansion = (normalize(part) for part in item.split("=", 1))
        if not short or not expansion:
            raise ValueError(f"Invalid abbreviation {item!r}; both sides are required")
        key = (short.casefold(), expansion.casefold())
        if key not in seen:
            seen.add(key)
            mappings.append((short, expansion))
    return mappings


def add_abbreviation_examples(
    train_rows: list[dict[str, str]], mappings: list[tuple[str, str]]
) -> list[dict[str, str]]:
    """Teach expansion both as a standalone pair and in sentence context."""
    augmented = list(train_rows)
    seen = {(row["source"], row["target"]) for row in augmented}

    def add(source: str, target: str) -> None:
        pair = (normalize(source), normalize(target))
        if pair[0] and pair[1] and pair not in seen:
            seen.add(pair)
            augmented.append({"source": pair[0], "target": pair[1]})

    for short, expansion in mappings:
        add(short, expansion)
        pattern = re.compile(rf"(?<!\w){re.escape(expansion)}(?!\w)", re.IGNORECASE)
        for row in train_rows:
            # Build synthetic OCR input from the known correct target, while
            # retaining the full correct sentence as the training label.
            if pattern.search(row["target"]):
                noisy_source = pattern.sub(short, row["target"])
                add(noisy_source, row["target"])

    return augmented


@dataclass
class CorrectionDataset(torch.utils.data.Dataset):
    rows: list[dict[str, str]]
    tokenizer: object
    max_length: int

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.rows[index]
        encoded = self.tokenizer(
            row["source"], truncation=True, max_length=self.max_length
        )
        labels = self.tokenizer(
            text_target=row["target"], truncation=True, max_length=self.max_length
        )
        encoded["labels"] = labels["input_ids"]
        return encoded


def build_training_args(args: argparse.Namespace) -> Seq2SeqTrainingArguments:
    """Use the eval_strategy name supported by the installed Transformers version."""
    supported = inspect.signature(Seq2SeqTrainingArguments).parameters
    eval_key = "eval_strategy" if "eval_strategy" in supported else "evaluation_strategy"
    values = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": 100,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "fp16": torch.cuda.is_available(),
        "report_to": [],
        "seed": args.seed,
    }
    values[eval_key] = "epoch"
    return Seq2SeqTrainingArguments(**values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--train", type=Path, default=DEFAULT_DATA / "correction_train.csv")
    parser.add_argument(
        "--extra-train",
        type=Path,
        action="append",
        default=[],
        help="Additional CSV/JSONL with source,target pairs; may be repeated.",
    )
    parser.add_argument(
        "--extra-repeat",
        type=int,
        default=1,
        help="Repeat each extra-train pair this many times to weight reviewed examples.",
    )
    parser.add_argument("--validation", type=Path, default=DEFAULT_DATA / "correction_val.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--abbreviation",
        action="append",
        default=[],
        metavar="SHORT=EXPANSION",
        help='Explicit expansion to learn; repeat as needed, e.g. "HN=Hà Nội".',
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.max_length < 8 or args.epochs <= 0:
        raise ValueError("batch-size, max-length, and epochs must be positive")
    if args.extra_repeat < 1:
        raise ValueError("extra-repeat must be at least 1")
    if not args.model.exists():
        raise FileNotFoundError(f"ViT5 checkpoint not found: {args.model}")

    train_rows = read_pairs(args.train)
    for extra_path in args.extra_train:
        extra_rows = read_pairs(extra_path)
        train_rows.extend(extra_rows * args.extra_repeat)
    validation_rows = read_pairs(args.validation)
    mappings = parse_abbreviations(args.abbreviation)
    train_rows = add_abbreviation_examples(train_rows, mappings)

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model), use_fast=(args.model / "tokenizer.json").is_file()
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(str(args.model))
    train_dataset = CorrectionDataset(train_rows, tokenizer, args.max_length)
    validation_dataset = CorrectionDataset(validation_rows, tokenizer, args.max_length)
    trainer_kwargs = {
        "model": model,
        "args": build_training_args(args),
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
    }
    trainer_params = inspect.signature(Seq2SeqTrainer).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Seq2SeqTrainer(
        **trainer_kwargs,
    )

    print(f"Training pairs: {len(train_rows)} (includes abbreviation examples)")
    print(f"Validation pairs: {len(validation_rows)}")
    print(f"Abbreviation mappings: {mappings or 'none'}")
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved fine-tuned ViT5 to {args.output_dir}")


if __name__ == "__main__":
    main()
