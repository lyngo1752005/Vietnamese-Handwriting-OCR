"""
T26 - Xuất văn bản OCR đã tái cấu trúc thành DOCX.
Chuyển logic định dạng Word từ notebook T26_T28_hoan_thien_da_bo_sung.ipynb.
"""

from pathlib import Path
import re
import fitz

from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

try:
    from .reconstruction import la_dau_muc, doc_bang_dong, nhom_dong_thanh_doan
except ImportError:
    from reconstruction import la_dau_muc, doc_bang_dong, nhom_dong_thanh_doan


def xuat_docx(cac_doan, duong_dan, tieu_de=None, co_danh_so=False):
    """
    Xuất danh sách đoạn từ nhom_dong_thanh_doan() thành file DOCX.

    Mỗi đoạn được tạo thành một paragraph; các dòng trong cùng đoạn
    được giữ bằng ký tự xuống dòng. Đầu mục được in đậm, danh sách
    có dấu đầu dòng được định dạng thành List Bullet.
    """
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2)
    sec.bottom_margin = Cm(2)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.space_after = Pt(5)

    if tieu_de:
        p_tieu_de = doc.add_heading(str(tieu_de), level=1)
        p_tieu_de.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for doan in cac_doan:
        cac_dong = [
            str(dong.get("text_chuan", "")).strip()
            for dong in doan
            if str(dong.get("text_chuan", "")).strip()
        ]
        if not cac_dong:
            continue

        noi_dung = "\n".join(cac_dong)
        dong_dau = cac_dong[0]

        if re.match(r"^[-•●▪]\s*", dong_dau):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(re.sub(r"^[-•●▪]\s*", "", noi_dung))
        elif la_dau_muc(dong_dau):
            p = doc.add_paragraph()
            run = p.add_run(noi_dung)
            run.bold = True
            p.paragraph_format.space_before = Pt(8)
        else:
            p = doc.add_paragraph(noi_dung)
            p.paragraph_format.first_line_indent = Cm(0.7)

    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    doc.save(duong_dan)
    return duong_dan


def xuat_csv_sang_docx(duong_dan_csv, duong_dan_docx, tieu_de=None):
    """
    Hàm tương thích trực tiếp với dữ liệu CSV T26.
    Ưu tiên cột noi_dung_du_doan; cũng nhận các tên cột OCR phổ biến.
    """
    df = doc_bang_dong(duong_dan_csv)
    cac_doan = nhom_dong_thanh_doan(df)
    if tieu_de is None:
        tieu_de = f"KẾT QUẢ NHẬN DẠNG CHỮ VIẾT - {Path(duong_dan_csv).stem}"
    tep = xuat_docx(cac_doan, duong_dan_docx, tieu_de=tieu_de)

    return {
        "duong_dan": str(tep),
        "so_dong_csv": int(len(df)),
        "so_dong_co_noi_dung": int(df["text_chuan"].astype(str).str.strip().ne("").sum()),
        "so_ky_tu": int(df["text_chuan"].astype(str).str.len().sum()),
        "so_doan": len(cac_doan),
    }


def kiem_tra_docx(duong_dan):
    """Kiểm tra DOCX có mở được và có nội dung hay không."""
    doc = Document(duong_dan)
    texts = [p.text for p in doc.paragraphs if p.text.strip()]
    return {
        "so_doan_docx": len(texts),
        "co_noi_dung": bool(texts),
        "van_ban_mau": texts[:4],
    }

def xuat_txt(cac_doan, duong_dan, tieu_de=None):
    """
    Xuất danh sách đoạn văn bản OCR đã tái cấu trúc thành file TXT.
    """

    noi_dung = []

    if tieu_de:
        noi_dung.append(str(tieu_de))
        noi_dung.append("")

    for doan in cac_doan:
        cac_dong = [
            str(dong.get("text_chuan", "")).strip()
            for dong in doan
            if str(dong.get("text_chuan", "")).strip()
        ]

        if cac_dong:
            noi_dung.append("\n".join(cac_dong))
            noi_dung.append("")

    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(parents=True, exist_ok=True)

    duong_dan.write_text(
        "\n".join(noi_dung),
        encoding="utf-8"
    )

    return duong_dan

def xuat_pdf(cac_doan, duong_dan, tieu_de=None):
    """
    Xuất danh sách đoạn văn bản OCR đã tái cấu trúc thành PDF.

    Sử dụng font DejaVuSans để hỗ trợ tiếng Việt có dấu.
    Tự động xuống dòng và tạo trang mới khi nội dung đầy trang.
    """

    # Xác định đường dẫn font Unicode
    thu_muc_goc = Path(__file__).resolve().parent.parent
    duong_dan_font = (
        thu_muc_goc / "assets" / "fonts" / "DejaVuSans.ttf"
    )

    if not duong_dan_font.exists():
        raise FileNotFoundError(
            f"Không tìm thấy font Unicode: {duong_dan_font}"
        )

    # Tạo tài liệu PDF
    doc = fitz.open()

    # Khổ giấy A4
    rong_trang = 595
    cao_trang = 842

    le_trai = 56
    le_phai = 56
    le_tren = 56
    le_duoi = 56

    kich_thuoc_chu = 12
    khoang_dong = 19

    # Tạo trang đầu tiên
    trang = doc.new_page(
        width=rong_trang,
        height=cao_trang
    )

    vi_tri_y = le_tren

    def tao_trang_moi():
        nonlocal trang, vi_tri_y

        trang = doc.new_page(
            width=rong_trang,
            height=cao_trang
        )
        vi_tri_y = le_tren

    def chen_dong(text, fontsize=12, bold=False):
        nonlocal trang, vi_tri_y

        # Hiện tại sử dụng font DejaVuSans thường.
        # Tham số bold được giữ để phân loại nội dung.
        chieu_cao_dong = fontsize * 1.6

        chieu_rong = rong_trang - le_trai - le_phai

        # Tách dòng theo độ rộng trang
        cac_tu = str(text).split()
        cac_dong = []
        dong_hien_tai = ""

        for tu in cac_tu:
            dong_thu = (
                f"{dong_hien_tai} {tu}".strip()
            )

            do_rong = fitz.get_text_length(
                dong_thu,
                fontname="DejaVuSans",
                fontfile=str(duong_dan_font),
                fontsize=fontsize
            )

            if do_rong <= chieu_rong:
                dong_hien_tai = dong_thu
            else:
                if dong_hien_tai:
                    cac_dong.append(dong_hien_tai)
                dong_hien_tai = tu

        if dong_hien_tai:
            cac_dong.append(dong_hien_tai)

        # Ghi từng dòng vào PDF
        for dong in cac_dong:
            if vi_tri_y + chieu_cao_dong > cao_trang - le_duoi:
                tao_trang_moi()

            trang.insert_text(
                (le_trai, vi_tri_y),
                dong,
                fontname="DejaVuSans",
                fontfile=str(duong_dan_font),
                fontsize=fontsize
            )

            vi_tri_y += chieu_cao_dong

    # Xuất tiêu đề
    if tieu_de:
        chen_dong(str(tieu_de), fontsize=16)
        vi_tri_y += 15

    # Xuất nội dung từng đoạn
    for doan in cac_doan:
        cac_dong = [
            str(dong.get("text_chuan", "")).strip()
            for dong in doan
            if str(dong.get("text_chuan", "")).strip()
        ]

        if not cac_dong:
            continue

        for dong in cac_dong:
            chen_dong(
                dong,
                fontsize=kich_thuoc_chu
            )

        # Khoảng cách giữa các đoạn
        vi_tri_y += khoang_dong

    # Lưu file PDF
    duong_dan = Path(duong_dan)
    duong_dan.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    doc.save(duong_dan)
    doc.close()

    return duong_dan
