
import pytest

from src.correction.protection import protect_text, restore_text


def test_protect_numbers_names_and_abbreviations():
    original = "Nam 2026 hoc AI va OCR tai Ha Noi"

    parts, replacements = protect_text(
        original,
        protected_numbers=["2026"],
        protected_names=["Ha Noi"],
        protected_abbreviations=["AI", "OCR"]
    )

    # Kiểm tra các nội dung quan trọng được tách riêng.
    protected_contents = [
        part["text"]
        for part in parts
        if part["type"] == "protected"
    ]

    assert "2026" in protected_contents
    assert "Ha Noi" in protected_contents
    assert "AI" in protected_contents
    assert "OCR" in protected_contents

    # Kiểm tra danh sách nội dung được bảo vệ.
    assert set(replacements) == {"2026", "Ha Noi", "AI", "OCR"}

    # Ghép lại phải khôi phục chính xác văn bản ban đầu.
    restored_text = restore_text(parts)

    assert restored_text == original


def test_protect_empty_text():
    with pytest.raises(ValueError):
        protect_text("")


def test_protect_invalid_type():
    with pytest.raises(TypeError):
        protect_text(123)


def test_restore_invalid_parts():
    with pytest.raises(ValueError):
        restore_text([
            {
                "type": "unknown",
                "text": "2026"
            }
        ])


def test_restore_invalid_part_type():
    with pytest.raises(TypeError):
        restore_text(["Van ban sai dinh dang"])


def test_restore_missing_text():
    with pytest.raises(TypeError):
        restore_text([
            {
                "type": "protected"
            }
        ])


def test_restore_preserves_spaces():
    parts = [
        {"type": "protected", "text": "Nguyen Van An"},
        {"type": "editable", "text": " sinh nam "},
        {"type": "protected", "text": "2003"}
    ]

    assert restore_text(parts) == "Nguyen Van An sinh nam 2003"
