
import re


def protect_text(
    text: str,
    protected_numbers=None,
    protected_names=None,
    protected_abbreviations=None
):
    """
    Tách văn bản thành các đoạn cần hiệu chỉnh và các nội dung
    quan trọng cần giữ nguyên.

    Trả về:
    - protected_text: Danh sách các đoạn (loại và nội dung).
    - replacements: Danh sách nội dung được bảo vệ.
    """

    if not isinstance(text, str):
        raise TypeError("text phải là chuỗi ký tự")

    if not text.strip():
        raise ValueError("Văn bản đầu vào không được để trống")

    protected_numbers = protected_numbers or []
    protected_names = protected_names or []
    protected_abbreviations = protected_abbreviations or []

    protected_terms = (
        protected_numbers
        + protected_names
        + protected_abbreviations
    )

    protected_terms = list(dict.fromkeys(
        term for term in protected_terms
        if isinstance(term, str) and term.strip()
    ))

    protected_terms.sort(key=len, reverse=True)

    if not protected_terms:
        return [{"type": "editable", "text": text}], []

    pattern = re.compile(
        "(" + "|".join(re.escape(term) for term in protected_terms) + ")"
    )

    parts = []
    replacements = []

    last_end = 0

    for match in pattern.finditer(text):

        if match.start() > last_end:
            parts.append({
                "type": "editable",
                "text": text[last_end:match.start()]
            })

        original = match.group(0)

        parts.append({
            "type": "protected",
            "text": original
        })

        replacements.append(original)

        last_end = match.end()

    if last_end < len(text):
        parts.append({
            "type": "editable",
            "text": text[last_end:]
        })

    return parts, replacements


def restore_text(parts):
    """
    Ghép các đoạn đã hiệu chỉnh với nội dung được bảo vệ.
    """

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
