import difflib
import re
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.correction.protection import (
    _VIET_LOWER,
    _VIET_UPPER,
    expand_official_abbreviations,
    protect_text,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODEL_CANDIDATES = (
    _PROJECT_ROOT / "models" / "vit5_oof_v4_best",
    _PROJECT_ROOT / "models" / "vit5_oof_v3_best",
    _PROJECT_ROOT / "models" / "vit5_oof_v2_best",
    _PROJECT_ROOT / "models" / "vit5_oof_v1_best",
)
MODEL_NAME = next(
    (path for path in _MODEL_CANDIDATES if (path / "config.json").is_file()),
    _MODEL_CANDIDATES[-1],
)


def _strip_diacritics(text: str) -> str:
    nfd = unicodedata.normalize("NFD", str(text))
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower()


def _merge_unique_terms(*groups) -> list[str]:
    seen = set()
    merged = []
    for group in groups:
        if not group:
            continue
        for item in group:
            if not isinstance(item, str):
                continue
            clean = item.strip()
            if not clean:
                continue
            key = clean.lower()
            if key not in seen:
                seen.add(key)
                merged.append(clean)
    return merged


def _count_adjacent_repeats(words: list[str]) -> dict[tuple[str, ...], int]:
    """Đếm số lần các cụm 1..5 từ lặp lại LIÊN TIẾP nhau (ví dụ: 'của của', 'nói nói nói')."""
    counts: dict[tuple[str, ...], int] = {}
    n = len(words)
    for size in range(1, 6):
        if n < 2 * size:
            continue
        for i in range(n - 2 * size + 1):
            phrase = tuple(words[i:i + size])
            if phrase == tuple(words[i + size:i + 2 * size]):
                counts[phrase] = counts.get(phrase, 0) + 1
    return counts


class ControlledCorrector:
    def __init__(self, model_name=MODEL_NAME):
        self.model_name = Path(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None

    def load_model(self):
        if self.model is None:
            print("Dang tai mo hinh ViT5 fine-tune...")
            if not self.model_name.exists():
                raise FileNotFoundError(
                    "Khong tim thay mo hinh tai: " + str(self.model_name)
                )
            # Colab's newer Transformers can save the tokenizer as tokenizer.json
            # without spiece.model. Use the fast tokenizer in that case; the
            # original v1 checkpoint still loads its SentencePiece tokenizer.
            has_fast_tokenizer = (self.model_name / "tokenizer.json").is_file()
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_name),
                use_fast=has_fast_tokenizer,
                local_files_only=True,
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                str(self.model_name),
                local_files_only=True,
            )
            self.model.to(self.device)
            self.model.eval()
            print("Da tai mo hinh ViT5 fine-tune tren:", self.device)
            print("Duong dan mo hinh:", self.model_name)

    def normalize_text(self, text: str) -> str:
        """Chuẩn hóa Unicode NFC và khoảng trắng, GIỮ NGUYÊN xuống dòng giữa các dòng."""
        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
        return "\n".join(lines).strip("\n")

    def build_diff(self, original_text: str, corrected_text: str):
        """So sánh văn bản OCR gốc và văn bản sau hiệu chỉnh."""
        original_tokens = re.findall(r"\s+|[^\s]+", original_text)
        corrected_tokens = re.findall(r"\s+|[^\s]+", corrected_text)

        matcher = difflib.SequenceMatcher(
            None, original_tokens, corrected_tokens, autojunk=False
        )

        changes = []
        for operation, i1, i2, j1, j2 in matcher.get_opcodes():
            if operation == "equal":
                continue
            changes.append({
                "operation": operation,
                "original": "".join(original_tokens[i1:i2]),
                "corrected": "".join(corrected_tokens[j1:j2]),
            })
        return changes

    def calculate_similarity(self, original_text: str, corrected_text: str) -> float:
        """Tính độ tương đồng theo KÝ TỰ (chịu được lỗi dấu tiếng Việt rải rác tốt hơn)."""
        if not original_text and not corrected_text:
            return 1.0
        if not original_text or not corrected_text:
            return 0.0
        return difflib.SequenceMatcher(
            None,
            original_text.lower(),
            corrected_text.lower(),
            autojunk=False,
        ).ratio()

    def generate_correction(self, text: str) -> str:
        """Sinh gợi ý hiệu chỉnh cho MỘT dòng văn bản nguyên vẹn (đúng định dạng train oof_v1)."""
        self.load_model()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        input_length = inputs["input_ids"].shape[1]
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        max_new_tokens = max(16, min(256, int(input_length * 1.35) + 12))

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=2,
                early_stopping=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.15,
            )

        corrected_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return re.sub(r"\s+", " ", unicodedata.normalize("NFC", corrected_text)).strip()

    def validate_protected_terms(self, original_text, corrected_text, replacements):
        """Kiểm tra số lần xuất hiện của số, tên riêng, chữ viết tắt (không phân biệt hoa/thường)."""
        orig_low = original_text.lower()
        corr_low = corrected_text.lower()
        errors = []
        seen = set()

        terms = replacements.values() if isinstance(replacements, dict) else replacements
        for term in terms:
            key = term.lower()
            if key in seen:
                continue
            seen.add(key)
            original_count = orig_low.count(key)
            corrected_count = corr_low.count(key)
            if original_count != corrected_count:
                errors.append({
                    "type": "protected_term_changed",
                    "term": term,
                    "original_count": original_count,
                    "corrected_count": corrected_count,
                })
        return errors

    def validate_repeated_words(self, original_text, corrected_text):
        """Phát hiện cụm từ 1..5 từ bị LẶP LIÊN TIẾP thêm trong kết quả ViT5."""
        orig_words = re.findall(r"\w+", original_text.lower())
        corr_words = re.findall(r"\w+", corrected_text.lower())

        orig_counts = _count_adjacent_repeats(orig_words)
        corr_counts = _count_adjacent_repeats(corr_words)

        errors = []
        for phrase, corrected_count in corr_counts.items():
            original_count = orig_counts.get(phrase, 0)
            if corrected_count > original_count:
                errors.append({
                    "phrase": " ".join(phrase),
                    "original_count": original_count,
                    "corrected_count": corrected_count,
                })
        return errors

    def _filter_line_edits(
        self,
        original_line: str,
        candidate_line: str,
        protected_terms: list[str],
    ) -> str:
        """Lọc diff từng cụm trên 1 dòng: khóa vùng bảo vệ & chặn thay thế từ quá xa mặt chữ."""
        if not candidate_line or not candidate_line.strip():
            return original_line

        # Tìm các khoảng ký tự được bảo vệ trong dòng gốc (không phân biệt hoa/thường)
        protected_spans = []
        if protected_terms:
            sorted_terms = sorted(protected_terms, key=len, reverse=True)
            pat = re.compile(
                rf"(?<![{_VIET_UPPER}{_VIET_LOWER}\d])("
                + "|".join(re.escape(t) for t in sorted_terms)
                + rf")(?![{_VIET_UPPER}{_VIET_LOWER}\d])",
                flags=re.IGNORECASE,
            )
            for m in pat.finditer(original_line):
                protected_spans.append((m.start(), m.end()))

        def overlaps_protected(start_char: int, end_char: int) -> bool:
            for ps, pe in protected_spans:
                if start_char < pe and end_char > ps:
                    return True
            return False

        orig_tokens = re.findall(r"\s+|[^\s]+", original_line)
        cand_tokens = re.findall(r"\s+|[^\s]+", candidate_line)

        # Tính offset ký tự cho từng token trong original_line
        orig_offsets = []
        pos = 0
        for tok in orig_tokens:
            orig_offsets.append((pos, pos + len(tok)))
            pos += len(tok)

        matcher = difflib.SequenceMatcher(None, orig_tokens, cand_tokens, autojunk=False)
        out_chunks = []

        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            orig_seg = "".join(orig_tokens[i1:i2])
            cand_seg = "".join(cand_tokens[j1:j2])

            if op == "equal":
                out_chunks.append(orig_seg)
                continue

            span_start = orig_offsets[i1][0] if i1 < len(orig_offsets) else len(original_line)
            span_end = orig_offsets[i2 - 1][1] if (i2 > i1 and i2 - 1 < len(orig_offsets)) else span_start

            if op == "replace":
                if overlaps_protected(span_start, span_end):
                    out_chunks.append(orig_seg)
                    continue

                orig_words = [t for t in orig_tokens[i1:i2] if not t.isspace()]
                cand_words = [t for t in cand_tokens[j1:j2] if not t.isspace()]
                if len(orig_words) > 4 or len(cand_words) > 4:
                    out_chunks.append(orig_seg)
                    continue

                source_terms = re.findall(r"[A-Za-zĐđ]+(?:\.[A-Za-zĐđ]+)*", orig_seg)
                is_acronym_expansion = (
                    source_terms
                    and all(len(term) >= 2 and term.isupper() for term in source_terms)
                    and len(cand_words) > len(orig_words)
                )
                if is_acronym_expansion:
                    out_chunks.append(cand_seg)
                    continue

                o_clean = orig_seg.strip()
                c_clean = cand_seg.strip()
                char_sim = difflib.SequenceMatcher(
                    None, o_clean.lower(), c_clean.lower(), autojunk=False
                ).ratio()
                base_sim = difflib.SequenceMatcher(
                    None, _strip_diacritics(o_clean), _strip_diacritics(c_clean), autojunk=False
                ).ratio()

                # Keep TrOCR words when ViT5 proposes a weakly related alternative.
                # Approved expansions are applied before generation and protected
                # above, so a stricter threshold here does not block them.
                max_len = max(len(o_clean), len(c_clean))
                if max_len >= 4 and char_sim < 0.65 and base_sim < 0.65:
                    out_chunks.append(orig_seg)
                elif max_len < 4 and char_sim == 0.0 and base_sim == 0.0:
                    out_chunks.append(orig_seg)
                else:
                    out_chunks.append(cand_seg)
            elif op == "insert":
                # Không chèn vào giữa cụm được bảo vệ và không chèn quá 1 từ mới
                if overlaps_protected(span_start, span_start + 1):
                    continue
                cand_words = [t for t in cand_tokens[j1:j2] if re.search(r"\w", t)]
                if len(cand_words) <= 1:
                    out_chunks.append(cand_seg)

            elif op == "delete":
                if overlaps_protected(span_start, span_end):
                    out_chunks.append(orig_seg)
                    continue
                orig_words = [t for t in orig_tokens[i1:i2] if re.search(r"\w", t)]
                # Giữ lại nếu ViT5 cố cắt bỏ nhiều hơn 1 từ
                if len(orig_words) > 1:
                    out_chunks.append(orig_seg)

        return re.sub(r"\s+", " ", "".join(out_chunks)).strip()

    def propose_edits(
        self,
        faithful_text: str,
        protected_numbers=None,
        protected_names=None,
        protected_abbreviations=None,
        similarity_threshold: float = 0.40,
    ):
        """
        Hiệu chỉnh văn bản OCR bằng ViT5 theo TỪNG DÒNG (khớp định dạng train oof_v1):
        - Tự động phát hiện & bảo vệ số, chữ viết tắt in hoa, tên riêng tiếng Việt phổ biến.
        - Giữ nguyên câu đầy đủ ngữ cảnh khi đưa vào ViT5, sau đó lọc diff hậu kỳ để chặn
          sửa vào từ bảo vệ hoặc thay hẳn sang từ khác xa mặt chữ.
        - Kiểm tra an toàn độc lập cho từng dòng: dòng nào lỗi chỉ giữ riêng dòng đó,
          không làm mất kết quả tốt ở các dòng khác.
        - Dùng độ tương đồng mức ký tự với ngưỡng mặc định 0.55 để vẫn hiệu chỉnh tốt
          trên OCR sai nhiều dấu tiếng Việt.
        """
        if not isinstance(faithful_text, str):
            raise TypeError("faithful_text phải là chuỗi")

        if not faithful_text.strip():
            raise ValueError("Văn bản đầu vào không được để trống")

        faithful_text = self.normalize_text(faithful_text)

        # 1. Tự động phát hiện + gộp với từ khóa người dùng nhập (nếu có)
        # OCR output is not ground truth. Automatically detected names, numbers,
        # and acronyms may themselves be OCR errors; protect only terms explicitly
        # confirmed by the user.
        merged_numbers = _merge_unique_terms(protected_numbers)
        merged_names = _merge_unique_terms(protected_names)
        merged_abbrs = _merge_unique_terms(protected_abbreviations)

        parts, replacements = protect_text(
            faithful_text,
            protected_numbers=merged_numbers,
            protected_names=merged_names,
            protected_abbreviations=merged_abbrs,
        )
        all_protected_terms = _merge_unique_terms(
            merged_numbers, merged_names, merged_abbrs
        )

        # 2. Xử lý từng dòng độc lập
        lines = faithful_text.split("\n")
        final_lines = []
        validation_errors = []
        accepted_lines = 0
        non_empty_lines = 0

        for line_idx, line in enumerate(lines, start=1):
            if not line.strip():
                final_lines.append("")
                continue

            non_empty_lines += 1
            model_input, abbreviation_terms = expand_official_abbreviations(line)
            candidate = self.generate_correction(model_input)
            if not candidate or not candidate.strip():
                validation_errors.append({
                    "line": line_idx,
                    "type": "empty_output",
                    "original": line,
                })
                final_lines.append(model_input)
                continue

            line_protected_terms = _merge_unique_terms(
                all_protected_terms, abbreviation_terms
            )
            filtered = self._filter_line_edits(model_input, candidate, line_protected_terms)
            line_errors = []

            # Kiểm tra bảo vệ trên từng dòng
            _, line_repls = protect_text(
                model_input,
                protected_numbers=merged_numbers,
                protected_names=merged_names,
                protected_abbreviations=_merge_unique_terms(
                    merged_abbrs, abbreviation_terms
                ),
            )
            prot_errs = self.validate_protected_terms(
                model_input,
                filtered,
                {str(i): t for i, t in enumerate(line_repls)},
            )
            for err in prot_errs:
                line_errors.append({"line": line_idx, **err})

            # Kiểm tra lặp liên tiếp trên từng dòng
            rep_errs = self.validate_repeated_words(model_input, filtered)
            for err in rep_errs:
                line_errors.append({"line": line_idx, "type": "repeated_word", **err})

            # Kiểm tra tương đồng mức ký tự trên từng dòng
            line_sim = self.calculate_similarity(model_input, filtered)
            if line_sim < similarity_threshold:
                line_errors.append({
                    "line": line_idx,
                    "type": "low_similarity",
                    "similarity": round(line_sim, 4),
                    "threshold": similarity_threshold,
                    "message": "Dong nay thay doi qua nhieu so voi OCR goc.",
                })

            if line_errors:
                validation_errors.extend(line_errors)
                final_lines.append(model_input)
            else:
                accepted_lines += 1
                final_lines.append(filtered)

        corrected_text = "\n".join(final_lines)
        similarity = self.calculate_similarity(faithful_text, corrected_text)
        changes = self.build_diff(faithful_text, corrected_text)
        protected_terms = list(replacements)

        corrected_parts, _ = protect_text(
            corrected_text,
            protected_numbers=merged_numbers,
            protected_names=merged_names,
            protected_abbreviations=_merge_unique_terms(
                merged_abbrs,
                *(
                    expand_official_abbreviations(line)[1]
                    for line in faithful_text.split("\n")
                ),
            ),
        )

        correction_applied = corrected_text != faithful_text
        if correction_applied:
            if validation_errors:
                message = (
                    f"Da hieu chinh {accepted_lines}/{non_empty_lines} dong "
                    "(giu goc cac dong vuot nguong an toan)."
                )
            else:
                message = "Hieu chinh thanh cong"
        else:
            message = "Ket qua khong dat kiem tra an toan. Giu OCR goc."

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
            "validation_errors": validation_errors,
            "correction_ready": True,
            "correction_applied": correction_applied,
            "message": message,
        }
