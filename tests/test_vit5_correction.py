from src.correction.protection import auto_detect_protected_terms, protect_text
from src.correction.vit5 import ControlledCorrector


def test_protect_text_is_case_insensitive_and_keeps_original_casing():
    text = "Tôi là Ngô khánh Ly ở Hà Nội"
    parts, replacements = protect_text(text, protected_names=["Ngô Khánh Ly"])
    protected = [p["text"] for p in parts if p["type"] == "protected"]
    assert protected == ["Ngô khánh Ly"]
    assert replacements == ["Ngô khánh Ly"]


def test_auto_detect_protected_terms_finds_names_numbers_and_abbreviations():
    text = "Tôi là Ngô khánh Ly, sinh năm 2026, học tại Hà Nội (HN)."
    detected = auto_detect_protected_terms(text)
    assert "2026" in detected["numbers"]
    assert "HN" in detected["abbreviations"]
    assert any("Ngô khánh Ly" == n for n in detected["names"])
    assert any("Hà Nội" == n for n in detected["names"])


def test_propose_edits_preserves_newlines_and_blocks_protected_or_wild_edits():
    corr = ControlledCorrector()
    # Giả lập ViT5: cố sửa "khánh" -> "Xuân", sửa đúng "đại lục" -> "đại học",
    # sửa "mó" -> "nó" (khi "nó" đã xuất hiện ở dòng trước), và sửa nhiều dấu ở dòng 3.
    mock_map = {
        "Tôi là Ngô khánh Ly. Hiện là sinh viên đại lục sư phạm HN": (
            "Tôi là Ngô Xuân Ly. Hiện là sinh viên đại học sư phạm HN"
        ),
        "nó có bộ lông màu vàng và rất hiền": "nó có bộ lông màu vàng và rất hiền",
        "mó cũng thích chơi đùa vui và tiêng cươi.": "nó cũng thích chơi đùa vui và tiếng cười.",
    }
    corr.generate_correction = lambda line: mock_map[line]

    text = "\n".join(mock_map.keys())
    res = corr.propose_edits(text)

    assert res["correction_applied"] is True
    out_lines = res["corrected_text"].split("\n")
    assert len(out_lines) == 3
    # Dòng 1: giữ nguyên "Ngô khánh Ly" và "HN", chấp nhận "đại học"
    assert "Ngô khánh Ly" in out_lines[0]
    assert "Ngô Xuân Ly" not in out_lines[0]
    assert "đại học" in out_lines[0]
    assert "HN" in out_lines[0]
    # Dòng 3: sửa nhiều dấu + sửa "mó" -> "nó" không bị báo lặp giả
    assert out_lines[2] == "nó cũng thích chơi đùa vui và tiếng cười."


def test_propose_edits_keeps_valid_lines_even_when_one_line_has_repetition_loop():
    corr = ControlledCorrector()
    mock_map = {
        "Chứ chó rất dễ thương": "Chú chó rất dễ thương",
        "một câu bị lỗi": "một câu bị lỗi lỗi",
    }
    corr.generate_correction = lambda line: mock_map[line]

    res = corr.propose_edits("\n".join(mock_map.keys()))
    assert res["correction_applied"] is True
    out_lines = res["corrected_text"].split("\n")
    assert out_lines[0] == "Chú chó rất dễ thương"
    assert out_lines[1] == "một câu bị lỗi"  # giữ gốc riêng dòng bị lặp
    assert any(e.get("type") == "repeated_word" for e in res["validation_errors"])


def test_propose_edits_accepts_high_error_vietnamese_diacritic_fixes():
    corr = ControlledCorrector()
    orig = "vùi và tiêng cươi."
    corr.generate_correction = lambda _: "vui và tiếng cười."

    res = corr.propose_edits(orig)
    assert res["correction_applied"] is True
    assert res["corrected_text"] == "vui và tiếng cười."
    assert res["similarity"] > 0.70
