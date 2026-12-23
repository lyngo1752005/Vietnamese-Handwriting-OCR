import re

_VIET_UPPER = "A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ"
_VIET_LOWER = "a-zđáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"

_VIET_SURNAMES = (
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ",
    "Đặng", "Bùi", "Đỗ", "Hồ", "Ngô", "Dương", "Lý", "Đào", "Đinh", "Đoàn",
    "Lâm", "Mai", "Trịnh", "Tô", "Cao", "Lưu", "Chu", "Tạ", "Trương", "Phùng",
    "Vương", "Tăng", "Hà", "Quách", "Thái", "Nghiêm", "Lương",
)

_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_ABBR_RE = re.compile(
    rf"(?<![{_VIET_UPPER}{_VIET_LOWER}\d])"
    rf"(?:[A-ZĐ]{{2,6}}|[A-ZĐ]{{2,}}\.[A-ZĐ]{{2,}})"
    rf"(?![{_VIET_UPPER}{_VIET_LOWER}\d])"
)
_SURNAME_ALT = "|".join(re.escape(s) for s in _VIET_SURNAMES)
_CAP_WORD = rf"[{_VIET_UPPER}][{_VIET_LOWER}]+"
_LOW_WORD = rf"[{_VIET_LOWER}]+"
# Bắt "Họ + Tên" hoặc "Họ + (đệm hoa hoặc thường do lỗi OCR) + Tên" (vd: "Ngô khánh Ly", "Nguyễn Văn An")
_SURNAME_NAME_RE = re.compile(
    rf"(?<![{_VIET_UPPER}{_VIET_LOWER}\d])"
    rf"(?:{_SURNAME_ALT})"
    rf"(?:\s+(?:{_CAP_WORD}|{_LOW_WORD})\s+{_CAP_WORD}|\s+{_CAP_WORD})"
    rf"(?![{_VIET_UPPER}{_VIET_LOWER}\d])"
)
# Bắt cụm danh từ riêng 2-3 từ viết hoa không nằm ngay đầu câu (vd: "Hà Nội", "Đà Nẵng")
_TITLE_PHRASE_RE = re.compile(
    rf"(?<![{_VIET_UPPER}{_VIET_LOWER}\d])"
    rf"({_CAP_WORD}(?:\s+{_CAP_WORD}){{1,2}})"
    rf"(?![{_VIET_UPPER}{_VIET_LOWER}\d])"
)

# Official abbreviations have exact, stable expansions. OCR spelling errors are
# handled by the trained corrector, not added to this small abbreviation table.
ABBREVIATION_EXPANSIONS = {
    "UBND": "Ủy ban nhân dân",
    "TP.HCM": "Thành phố Hồ Chí Minh",
    "ko": "không",
}


def expand_official_abbreviations(text: str) -> tuple[str, list[str]]:
    """Expand confirmed official acronyms and return expansions to protect."""
    protected = []
    for abbreviation, expansion in ABBREVIATION_EXPANSIONS.items():
        pattern = re.compile(rf"(?<!\w){re.escape(abbreviation)}(?!\w)")
        text, count = pattern.subn(lambda _match, value=expansion: value, text)
        if count:
            protected.append(expansion)
    return text, protected

def _dedupe_preserve_order(items):
    seen = set()
    result = []
    for item in items:
        clean = item.strip() if isinstance(item, str) else ""
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def auto_detect_protected_terms(text: str) -> dict[str, list[str]]:
    """Return possible protected terms for review, not automatic confirmation.

    OCR may misread a number, name, or acronym. Callers should pass a term to
    ``protect_text`` only after the user confirms it must remain unchanged.
    """
    if not isinstance(text, str) or not text.strip():
        return {"numbers": [], "abbreviations": [], "names": []}

    numbers = _dedupe_preserve_order(_NUMBER_RE.findall(text))
    abbreviations = _dedupe_preserve_order(_ABBR_RE.findall(text))

    names = []
    for match in _SURNAME_NAME_RE.finditer(text):
        names.append(match.group(0))

    for match in _TITLE_PHRASE_RE.finditer(text):
        # Bỏ qua nếu nằm ngay đầu dòng/đầu câu để tránh khóa nhầm từ thường viết hoa đầu câu
        prefix = text[:match.start()].rstrip()
        if not prefix or prefix[-1] in ".!?\n:":
            continue
        names.append(match.group(1))

    return {
        "numbers": numbers,
        "abbreviations": abbreviations,
        "names": _dedupe_preserve_order(names),
    }


def protect_text(
    text: str,
    protected_numbers=None,
    protected_names=None,
    protected_abbreviations=None,
):
    """
    Tách văn bản thành các đoạn cần hiệu chỉnh và các nội dung
    quan trọng cần giữ nguyên (so khớp không phân biệt hoa/thường).

    Trả về:
    - protected_text: Danh sách các đoạn (loại và nội dung).
    - replacements: Danh sách nội dung được bảo vệ đúng theo mặt chữ gốc.
    """

    if not isinstance(text, str):
        raise TypeError("text phải là chuỗi ký tự")

    if not text.strip():
        raise ValueError("Văn bản đầu vào không được để trống")

    protected_numbers = protected_numbers or []
    protected_names = protected_names or []
    protected_abbreviations = protected_abbreviations or []

    protected_terms = (
        list(protected_numbers)
        + list(protected_names)
        + list(protected_abbreviations)
    )

    protected_terms = _dedupe_preserve_order(protected_terms)
    protected_terms.sort(key=len, reverse=True)

    if not protected_terms:
        return [{"type": "editable", "text": text}], []

    pattern = re.compile(
        rf"(?<![{_VIET_UPPER}{_VIET_LOWER}\d])("
        + "|".join(re.escape(term) for term in protected_terms)
        + rf")(?![{_VIET_UPPER}{_VIET_LOWER}\d])",
        flags=re.IGNORECASE,
    )

    parts = []
    replacements = []

    last_end = 0

    for match in pattern.finditer(text):
        if match.start() > last_end:
            parts.append({
                "type": "editable",
                "text": text[last_end:match.start()],
            })

        original = match.group(0)
        parts.append({
            "type": "protected",
            "text": original,
        })
        replacements.append(original)
        last_end = match.end()

    if last_end < len(text):
        parts.append({
            "type": "editable",
            "text": text[last_end:],
        })

    return parts, replacements


def restore_text(parts):
    """Ghép các đoạn đã hiệu chỉnh với nội dung được bảo vệ."""

    if not isinstance(parts, list):
        raise TypeError("parts phải là danh sách")

    restored_text = ""

    for part in parts:
        if not isinstance(part, dict):
            raise TypeError("Mỗi phần tử phải là dictionary")

        if part.get("type") not in ("editable", "protected"):
            raise ValueError("Loại đoạn văn không hợp lệ")

        content = part.get("text")
        if not isinstance(content, str):
            raise TypeError("Nội dung đoạn văn phải là chuỗi")

        restored_text += content

    return restored_text
