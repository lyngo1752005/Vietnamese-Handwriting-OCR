
import re
import unicodedata
import torch
import difflib

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.correction.protection import protect_text, restore_text
from pathlib import Path

MODEL_NAME = Path("models") / "vit5_oof_v1_best"


class ControlledCorrector:

    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = None
        self.model = None

    def load_model(self):

        if self.model is None:
            print("Dang tai mo hinh ViT5 fine-tune...")

            if not self.model_name.exists():
                raise FileNotFoundError(
                    "Khong tim thay mo hinh tai: "
                    + str(self.model_name)
                )

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_name),
                use_fast=False,
                local_files_only=True
            )

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                str(self.model_name),
                local_files_only=True
            )

            self.model.to(self.device)
            self.model.eval()

            print("Da tai mo hinh ViT5 fine-tune tren:", self.device)
            print("Duong dan mo hinh:", self.model_name)

    def normalize_text(self, text):
        """Chuẩn hóa Unicode và khoảng trắng."""

        text = unicodedata.normalize("NFC", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()
    
    def build_diff(self, original_text, corrected_text):
        """
        So sánh văn bản OCR gốc và văn bản sau hiệu chỉnh.

        Trả về danh sách các thay đổi:
        - replace: thay thế nội dung
        - insert: thêm nội dung
        - delete: xóa nội dung
        """

        original_tokens = re.findall(r"\s+|[^\s]+", original_text)
        corrected_tokens = re.findall(r"\s+|[^\s]+", corrected_text)

        matcher = difflib.SequenceMatcher(
            None,
            original_tokens,
            corrected_tokens,
            autojunk=False
        )

        changes = []

        for operation, i1, i2, j1, j2 in matcher.get_opcodes():

            if operation == "equal":
                continue

            changes.append({
                "operation": operation,
                "original": "".join(original_tokens[i1:i2]),
                "corrected": "".join(corrected_tokens[j1:j2])
            })

        return changes
    
    def calculate_similarity(self, original_text, corrected_text):
        """
        Tính tỷ lệ tương đồng giữa văn bản gốc
        và văn bản sau hiệu chỉnh.

        Giá trị trả về nằm trong khoảng 0 đến 1.
        """

        return difflib.SequenceMatcher(
            None,
            original_text.split(),
            corrected_text.split(),
            autojunk=False
        ).ratio()

    def generate_correction(self, text):
        """Gửi toàn bộ văn bản gốc vào ViT5."""

        self.load_model()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        input_length = inputs["input_ids"].shape[1]

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        max_new_tokens = max(
            16,
            min(256, int(input_length * 1.3) + 10)
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2
            )

        corrected_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return self.normalize_text(corrected_text)

    def validate_protected_terms(
        self,
        original_text,
        corrected_text,
        replacements
    ):
        """
        Kiểm tra số lần xuất hiện của số, tên riêng,
        chữ viết tắt trong văn bản sau hiệu chỉnh.
        """

        errors = []

        for term in replacements.values():

            original_count = original_text.count(term)
            corrected_count = corrected_text.count(term)

            if original_count != corrected_count:
                errors.append({
                    "term": term,
                    "original_count": original_count,
                    "corrected_count": corrected_count
                })

        return errors
    
    
    def validate_repeated_words(self, original_text, corrected_text):
        """
        Phát hiện từ hoặc cụm từ bị lặp thêm trong kết quả ViT5.

        Kiểm tra các cụm liên tiếp có độ dài từ 1 đến 5 từ.
        Nếu kết quả ViT5 làm tăng số lần xuất hiện của một
        cụm đã lặp, hệ thống sẽ cảnh báo.
        """

        from collections import Counter

        def get_ngrams(text):
            words = re.findall(r"\w+", text.lower())

            ngrams = Counter()

            for size in range(1, 6):
                for index in range(len(words) - size + 1):
                    phrase = tuple(words[index:index + size])
                    ngrams[phrase] += 1

            return ngrams

        original_ngrams = get_ngrams(original_text)
        corrected_ngrams = get_ngrams(corrected_text)

        errors = []

        for phrase, corrected_count in corrected_ngrams.items():

            original_count = original_ngrams.get(phrase, 0)

            if corrected_count > original_count and corrected_count >= 2:
                errors.append({
                    "phrase": " ".join(phrase),
                    "original_count": original_count,
                    "corrected_count": corrected_count
                })

        return errors


    
    
    
    def propose_edits(
        self,
        faithful_text: str,
        protected_numbers=None,
        protected_names=None,
        protected_abbreviations=None
    ):
        """
        Hiệu chỉnh văn bản bằng ViT5 có kiểm soát.

        - Bảo vệ số, tên riêng và chữ viết tắt.
        - Kiểm tra từ lặp.
        - Kiểm tra mức độ thay đổi.
        - Tạo danh sách diff.
        - Giữ OCR gốc nếu kết quả không đạt kiểm tra.
        """

        if not isinstance(faithful_text, str):
            raise TypeError("faithful_text phải là chuỗi")

        if not faithful_text.strip():
            raise ValueError("Văn bản đầu vào không được để trống")

        faithful_text = self.normalize_text(faithful_text)

        # 1. Tách văn bản thành đoạn cần sửa và đoạn bảo vệ.
        parts, replacements = protect_text(
            faithful_text,
            protected_numbers=protected_numbers,
            protected_names=protected_names,
            protected_abbreviations=protected_abbreviations
        )

        corrected_parts = []
        validation_errors = []

        # 2. Chỉ đưa các đoạn được phép sửa vào ViT5.
        for part in parts:

            original_part = part["text"]

            if part["type"] == "protected":
                corrected_parts.append({
                    "type": "protected",
                    "text": original_part
                })

            else:
                leading_spaces = re.match(
                    r"^\s*", original_part
                ).group()

                trailing_spaces = re.search(
                    r"\s*$", original_part
                ).group()

                end_index = len(original_part) - len(trailing_spaces)

                core_text = original_part[
                    len(leading_spaces):end_index
                ]

                if core_text.strip():
                    corrected_core = self.generate_correction(core_text)
                else:
                    corrected_core = core_text

                if not corrected_core:
                    validation_errors.append({
                        "type": "empty_output",
                        "original": original_part
                    })
                    corrected_core = core_text

                corrected_parts.append({
                    "type": "editable",
                    "text": (
                        leading_spaces
                        + corrected_core
                        + trailing_spaces
                    )
                })

        # 3. Ghép các đoạn sau hiệu chỉnh.
        corrected_text = restore_text(corrected_parts)

        # 4. Kiểm tra số, tên riêng và chữ viết tắt.
        protected_terms = list(replacements)

        validation_errors.extend(
            self.validate_protected_terms(
                faithful_text,
                corrected_text,
                {
                    str(index): term
                    for index, term in enumerate(protected_terms)
                }
            )
        )

        # 5. Kiểm tra từ lặp.
        repetition_errors = self.validate_repeated_words(
            faithful_text,
            corrected_text
        )

        validation_errors.extend([
            {
                "type": "repeated_word",
                **error
            }
            for error in repetition_errors
        ])

        # 6. Kiểm tra mức độ thay đổi.
        similarity = self.calculate_similarity(
            faithful_text,
            corrected_text
        )

        similarity_threshold = 0.70

        if similarity < similarity_threshold:
            validation_errors.append({
                "type": "low_similarity",
                "similarity": round(similarity, 4),
                "threshold": similarity_threshold,
                "message": "Ket qua hieu chinh thay doi qua nhieu so voi OCR goc."
            })

        # 7. Nếu có lỗi, giữ nguyên OCR gốc.
        if validation_errors:

            corrected_text = faithful_text

            corrected_parts = [
                {
                    "type": part["type"],
                    "text": part["text"]
                }
                for part in parts
            ]

            changes = self.build_diff(
                faithful_text,
                corrected_text
            )

            return {
                "faithful_text": faithful_text,
                "protected_text": parts,
                "corrected_protected_text": corrected_parts,
                "corrected_text": faithful_text,
                "changes": changes,
                "similarity": round(similarity, 4),
                "similarity_threshold": similarity_threshold,
                "protected_terms": protected_terms,
                "replacements": replacements,
                "validation_errors": validation_errors,
                "correction_ready": True,
                "correction_applied": False,
                "message": "Ket qua khong dat kiem tra an toan. Giu OCR goc."
            }

        # 8. Chấp nhận kết quả.
        changes = self.build_diff(
            faithful_text,
            corrected_text
        )

        return {
            "faithful_text": faithful_text,
            "protected_text": parts,
            "corrected_protected_text": corrected_parts,
            "corrected_text": corrected_text,
            "changes": changes,
            "similarity": round(similarity, 4),
            "similarity_threshold": similarity_threshold,
            "protected_terms": protected_terms,
            "replacements": replacements,
            "validation_errors": [],
            "correction_ready": True,
            "correction_applied": True,
            "message": "Hieu chinh thanh cong"
        }
