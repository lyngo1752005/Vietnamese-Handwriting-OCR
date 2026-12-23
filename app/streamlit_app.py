import hashlib
from io import BytesIO

import fitz
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

# =====================================================
# 1. CẤU HÌNH HỆ THỐNG
# =====================================================

st.set_page_config(
    page_title="Vietnamese Handwriting OCR",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

import os

API_URL = st.secrets.get(
    "API_URL",
    os.getenv("API_URL", "http://127.0.0.1:8000")
).rstrip("/")

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# =====================================================
# 2. GIAO DIỆN SÁNG (LIGHT MODE)
# =====================================================

st.markdown(
    """
<style>
    /* Nền tổng thể sáng, sạch, dễ đọc */
    .stApp {
        background: #F8FAFC;
        color: #0F172A;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    /* Sidebar sáng rõ ràng */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #0F172A;
    }

    /* Khung card trắng */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }

    /* Header chính */
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 60%, #EEF2FF 100%);
        border: 1px solid #DBEAFE;
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }

    .hero-title {
        color: #0F172A;
        font-size: 28px;
        font-weight: 800;
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        color: #475569;
        font-size: 14.5px;
        margin: 0;
    }

    .hero-badge {
        background: #FFFFFF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12.5px;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Thanh tiến trình 4 bước */
    .stepper {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-bottom: 20px;
    }

    .step-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 10px 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 13px;
        color: #64748B;
        font-weight: 500;
    }

    .step-num {
        width: 24px;
        height: 24px;
        border-radius: 999px;
        background: #F1F5F9;
        color: #475569;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 700;
        flex-shrink: 0;
    }

    .step-item.active {
        border-color: #2563EB;
        background: #EFF6FF;
        color: #1E3A8A;
        font-weight: 600;
    }

    .step-item.active .step-num {
        background: #2563EB;
        color: #FFFFFF;
    }

    .step-item.done {
        border-color: #BBF7D0;
        background: #F0FDF4;
        color: #166534;
        font-weight: 600;
    }

    .step-item.done .step-num {
        background: #16A34A;
        color: #FFFFFF;
    }

    /* Tiêu đề section */
    .section-title {
        color: #0F172A;
        font-size: 16.5px;
        font-weight: 700;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Badge nhỏ cho từng mô hình */
    .model-tag {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 700;
        margin-bottom: 6px;
    }

    .model-tag-vit5 {
        background: #EEF2FF;
        color: #4338CA;
        border-color: #C7D2FE;
    }

    /* Thanh thông tin tài liệu */
    .meta-strip {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 18px;
        display: grid;
        grid-template-columns: 2fr 1fr 1fr 1.4fr;
        gap: 12px;
        margin: 12px 0 18px 0;
    }

    .meta-label {
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 2px;
    }

    .meta-value {
        font-size: 14px;
        color: #0F172A;
        font-weight: 700;
        word-break: break-word;
    }

    /* Khu vực xem trước ảnh giữ đúng tỷ lệ tự nhiên */
    [data-testid="stImage"] {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 10px;
    }

    [data-testid="stImage"] img {
        max-height: 520px;
        width: auto !important;
        max-width: 100%;
        object-fit: contain;
        margin: 0 auto;
        display: block;
        border-radius: 8px;
        background: #FFFFFF;
    }

    /* Khu vực upload */
    [data-testid="stFileUploader"] {
        background: #F8FAFC;
        border: 1.5px dashed #94A3B8;
        border-radius: 12px;
        padding: 10px;
    }

    /* Text area sáng, độ tương phản cao */
    .stTextArea textarea {
        background: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        line-height: 1.65;
        font-size: 14.5px;
    }

    .stTextArea textarea:focus {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 1px #2563EB !important;
    }

    /* Metric card */
    [data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 14px;
    }

    /* Nút bấm gọn đẹp */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 2.6rem;
    }

    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
    }

    /* Empty state */
    .empty-state {
        margin-top: 18px;
        padding: 40px 24px;
        text-align: center;
        background: #FFFFFF;
        border: 1.5px dashed #CBD5E1;
        border-radius: 16px;
    }

    .empty-state h3 {
        color: #0F172A;
        margin: 10px 0 6px 0;
    }

    .empty-state p {
        color: #64748B;
        margin: 0;
        font-size: 14.5px;
    }

    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        margin: 2px 0;
    }

    .pill-ok {
        background: #DCFCE7;
        color: #166534;
    }

    .pill-info {
        background: #DBEAFE;
        color: #1E40AF;
    }

    .pill-warn {
        background: #FEF3C7;
        color: #92400E;
    }

    .pill-err {
        background: #FEE2E2;
        color: #991B1B;
    }

    .footer-note {
        text-align: center;
        color: #64748B;
        font-size: 12px;
        padding: 12px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# 3. HÀM HỖ TRỢ
# =====================================================


def extract_text(data, keys):
    """Lấy văn bản từ các trường có thể có trong JSON API."""
    if not isinstance(data, dict):
        return None

    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, dict):
            for sub_key in ["text", "result", "corrected_text"]:
                sub_value = value.get(sub_key)
                if isinstance(sub_value, str) and sub_value.strip():
                    return sub_value
    return None


def get_file_signature(file_name, file_bytes):
    return hashlib.md5(file_name.encode("utf-8") + file_bytes).hexdigest()


def apply_manual_rotation(pil_image: Image.Image, rotation_deg: int) -> Image.Image:
    """
    Xoay ảnh thủ công theo góc độ CCW (0, 90, 180, 270) không mất chi tiết.
    """
    angle = int(rotation_deg) % 360
    if angle == 90:
        return pil_image.transpose(Image.Transpose.ROTATE_90)
    if angle == 180:
        return pil_image.transpose(Image.Transpose.ROTATE_180)
    if angle == 270:
        return pil_image.transpose(Image.Transpose.ROTATE_270)
    return pil_image


def draw_line_boxes_overlay(pil_image: Image.Image, line_boxes: list[dict], ai_rotation: int = 0) -> Image.Image:
    """Vẽ khung đa giác/chữ nhật các dòng đã tách lên bản sao ảnh để kiểm tra trực quan."""
    overlay = apply_manual_rotation(pil_image, ai_rotation).convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    for item in line_boxes:
        idx = item.get("line_index", "")
        poly = item.get("poly")
        bbox = item.get("bbox")
        if poly and len(poly) >= 4:
            pts = [(float(p[0]), float(p[1])) for p in poly]
            draw.polygon(pts, outline="#DC2626", width=4)
            lx = min(p[0] for p in pts)
            ly = max(4.0, min(p[1] for p in pts) - 26.0)
        elif bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            draw.rectangle([x1, y1, x2, y2], outline="#DC2626", width=4)
            lx, ly = x1, max(4.0, y1 - 26.0)
        else:
            continue
        draw.rectangle([lx, ly, lx + 30, ly + 24], fill="#2563EB")
        draw.text((lx + 8, ly + 5), str(idx), fill="#FFFFFF")
    return overlay


def orientation_label(width: int, height: int) -> str:
    if width > height * 1.05:
        return "Khổ ngang"
    if height > width * 1.05:
        return "Khổ dọc"
    return "Khổ vuông"


def export_document(endpoint, paragraphs, title):
    """Gửi dữ liệu các đoạn văn đến API để xuất tài liệu."""
    response = requests.post(
        f"{API_URL}/export/{endpoint}",
        json={"paragraphs": paragraphs, "title": title},
        timeout=120,
    )
    if response.status_code == 200:
        return response.content
    raise Exception(
        f"API xuất tài liệu lỗi HTTP {response.status_code}: {response.text}"
    )


def render_stepper(active_step: int):
    """Hiển thị thanh tiến trình 4 bước (1..4)."""
    steps = [
        (1, "Tải tài liệu"),
        (2, "Xem & chỉnh chiều"),
        (3, "Nhận diện OCR"),
        (4, "Hiệu chỉnh & Xuất file"),
    ]
    items_html = []
    for num, label in steps:
        if num < active_step:
            cls = "step-item done"
            icon = "✓"
        elif num == active_step:
            cls = "step-item active"
            icon = str(num)
        else:
            cls = "step-item"
            icon = str(num)
        items_html.append(
            f'<div class="{cls}"><span class="step-num">{icon}</span>'
            f"<span>{label}</span></div>"
        )
    st.markdown(f'<div class="stepper">{"".join(items_html)}</div>', unsafe_allow_html=True)


# Callback xoay ảnh thủ công (cập nhật session_state trước khi render widget)
def _rotate_left():
    st.session_state["rotation_deg"] = (st.session_state.get("rotation_deg", 0) + 90) % 360
    st.session_state["auto_orient_enabled"] = False


def _rotate_right():
    st.session_state["rotation_deg"] = (st.session_state.get("rotation_deg", 0) + 270) % 360
    st.session_state["auto_orient_enabled"] = False


def _rotate_180():
    st.session_state["rotation_deg"] = (st.session_state.get("rotation_deg", 0) + 180) % 360
    st.session_state["auto_orient_enabled"] = False


def _rotate_reset():
    st.session_state["rotation_deg"] = 0
    st.session_state["auto_orient_enabled"] = True


# Khởi tạo giá trị mặc định trong session_state
st.session_state.setdefault("rotation_deg", 0)
st.session_state.setdefault("auto_orient_enabled", False)


# =====================================================
# 4. SIDEBAR - TRẠNG THÁI HỆ THỐNG
# =====================================================

with st.sidebar:
    st.markdown("### ⚙️ Trạng thái hệ thống")
    st.caption("Vietnamese Handwriting OCR")
    st.divider()

    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            st.markdown(
                '<span class="status-pill pill-ok">● API Server đang hoạt động</span>',
                unsafe_allow_html=True,
            )
            st.write("")
            with st.container(border=True):
                st.markdown("**🤖 Mô hình AI**")
                if health_data.get("ocr_ready"):
                    state_txt = "Đã nạp" if health_data.get("ocr_loaded") else "Sẵn sàng"
                    st.markdown(
                        f'TrOCR: <span class="status-pill pill-ok">{state_txt}</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        'TrOCR: <span class="status-pill pill-warn">Chưa sẵn sàng</span>',
                        unsafe_allow_html=True,
                    )

                if health_data.get("correction_ready"):
                    if health_data.get("correction_loaded"):
                        st.markdown(
                            'ViT5: <span class="status-pill pill-ok">Đã nạp</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            'ViT5: <span class="status-pill pill-info">Sẵn sàng (nạp khi dùng)</span>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        'ViT5: <span class="status-pill pill-warn">Chưa sẵn sàng</span>',
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown(
                '<span class="status-pill pill-err">● API Server báo lỗi</span>',
                unsafe_allow_html=True,
            )
    except requests.exceptions.RequestException:
        st.markdown(
            '<span class="status-pill pill-err">● Không kết nối được API</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Địa chỉ: `{API_URL}`")

    st.divider()
    st.markdown("**📌 Quy trình 4 bước**")
    st.markdown(
        """
1. Tải ảnh (PNG/JPG) hoặc PDF lên.
2. Kiểm tra chiều ảnh, xoay nếu bị nghiêng/ngang.
3. Nhấn **Bắt đầu nhận diện OCR**.
4. Hiệu chỉnh bằng ViT5 và xuất DOCX / PDF / TXT.
"""
    )

    st.divider()
    st.markdown("**📂 Định dạng hỗ trợ**")
    st.caption("PNG, JPG, JPEG, PDF • Tối đa 10 MB • PDF tối đa 20 trang")


# =====================================================
# 5. HEADER CHÍNH
# =====================================================

st.markdown(
    """
<div class="hero-card">
    <div>
        <div class="hero-title">📝 Vietnamese Handwriting OCR</div>
        <p class="hero-subtitle">
            Nhận diện chữ viết tay tiếng Việt, tự động căn đúng chiều ảnh và hiệu chỉnh ngữ nghĩa với ViT5
        </p>
    </div>
    <div class="hero-badge">TrOCR + PaddleOCR + ViT5</div>
</div>
""",
    unsafe_allow_html=True,
)


# =====================================================
# 6. TẢI TÀI LIỆU
# =====================================================

with st.container(border=True):
    st.markdown(
        '<div class="section-title">📤 Bước 1 · Tải tài liệu</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Chọn hoặc kéo thả ảnh chữ viết tay / file PDF vào đây",
        type=["png", "jpg", "jpeg", "pdf"],
        help="Hỗ trợ ảnh PNG, JPG, JPEG và PDF. Tối đa 10 MB.",
    )


# =====================================================
# 7. XỬ LÝ TÀI LIỆU
# =====================================================

if uploaded_file is not None:
    file_name = uploaded_file.name
    file_bytes = uploaded_file.getvalue()
    file_size = len(file_bytes)
    file_extension = file_name.rsplit(".", 1)[-1].lower()
    signature = get_file_signature(file_name, file_bytes)

    # Reset toàn bộ state khi tải file mới
    if st.session_state.get("file_signature") != signature:
        st.session_state["file_signature"] = signature
        st.session_state["ocr_result"] = None
        st.session_state["faithful_text"] = ""
        st.session_state["corrected_text"] = ""
        st.session_state["correction_info"] = None
        st.session_state["paragraphs"] = []
        st.session_state["docx_data"] = None
        st.session_state["txt_data"] = None
        st.session_state["pdf_data"] = None
        st.session_state["rotation_deg"] = 0
        st.session_state["auto_orient_enabled"] = True

    # Xác định bước hiện tại trên stepper
    if st.session_state.get("ocr_result") is not None:
        render_stepper(4)
    else:
        render_stepper(2)

    if file_size == 0:
        st.error("❌ File không có dữ liệu.")
    elif file_size > MAX_FILE_SIZE:
        st.error("❌ File vượt quá dung lượng tối đa 10 MB.")
    else:
        # Đọc trước ảnh đã áp dụng EXIF + góc xoay thủ công để hiển thị và gửi API đồng nhất
        preview_image = None
        pdf_total_pages = None
        base_size_label = "-"

        try:
            if file_extension in ["png", "jpg", "jpeg"]:
                raw_image = ImageOps.exif_transpose(
                    Image.open(BytesIO(file_bytes))
                ).convert("RGB")
                preview_image = apply_manual_rotation(
                    raw_image, st.session_state.get("rotation_deg", 0)
                )
                base_size_label = (
                    f"{preview_image.width} × {preview_image.height} px · "
                    f"{orientation_label(preview_image.width, preview_image.height)}"
                )
            elif file_extension == "pdf":
                with fitz.open(stream=file_bytes, filetype="pdf") as pdf_doc:
                    pdf_total_pages = len(pdf_doc)
                    base_size_label = f"{pdf_total_pages} trang PDF"
        except Exception as error:
            st.error(f"Không thể đọc tài liệu: {error}")

        # Thanh thông tin tài liệu gọn gàng
        st.markdown(
            f"""
<div class="meta-strip">
    <div>
        <div class="meta-label">Tên tài liệu</div>
        <div class="meta-value">{file_name}</div>
    </div>
    <div>
        <div class="meta-label">Định dạng</div>
        <div class="meta-value">{file_extension.upper()}</div>
    </div>
    <div>
        <div class="meta-label">Dung lượng</div>
        <div class="meta-value">{file_size / (1024 * 1024):.2f} MB</div>
    </div>
    <div>
        <div class="meta-label">Kích thước / Hướng</div>
        <div class="meta-value">{base_size_label}</div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # -------------------------------------------------
        # 8. BỐ CỤC 2 CỘT: XEM TRƯỚC & ĐIỀU KHIỂN OCR
        # -------------------------------------------------

        col_left, col_right = st.columns([1.25, 1], gap="large")

        # CỘT TRÁI: XEM TRƯỚC & CHỈNH CHIỀU
        with col_left:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-title">🖼️ Bước 2 · Xem trước & chỉnh chiều</div>',
                    unsafe_allow_html=True,
                )

                if preview_image is not None:
                    rot_deg = st.session_state.get("rotation_deg", 0)
                    st.image(
                        preview_image,
                        caption=(
                            f"Kích thước gửi OCR: {preview_image.width} × {preview_image.height} px "
                            f"({orientation_label(preview_image.width, preview_image.height)})"
                            + (f" · Đã xoay thủ công {rot_deg}°" if rot_deg else " · Chiều gốc (đã áp EXIF)")
                        ),
                    )

                    st.write("")
                    r1, r2, r3, r4 = st.columns(4)
                    with r1:
                        st.button(
                            "↺ Trái 90°",
                            use_container_width=True,
                            on_click=_rotate_left,
                            key="btn_rot_left",
                        )
                    with r2:
                        st.button(
                            "↻ Phải 90°",
                            use_container_width=True,
                            on_click=_rotate_right,
                            key="btn_rot_right",
                        )
                    with r3:
                        st.button(
                            "↕ Xoay 180°",
                            use_container_width=True,
                            on_click=_rotate_180,
                            key="btn_rot_180",
                        )
                    with r4:
                        st.button(
                            "⟲ Ảnh gốc",
                            use_container_width=True,
                            on_click=_rotate_reset,
                            key="btn_rot_reset",
                            disabled=(rot_deg == 0),
                        )

                elif file_extension == "pdf":
                    if pdf_total_pages and pdf_total_pages > 0:
                        with fitz.open(stream=file_bytes, filetype="pdf") as pdf_document:
                            page_number = st.number_input(
                                "Chọn trang PDF để xem trước",
                                min_value=1,
                                max_value=pdf_total_pages,
                                value=1,
                                step=1,
                            )
                            page = pdf_document.load_page(int(page_number) - 1)
                            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                            pdf_preview = Image.open(BytesIO(pix.tobytes("png")))
                            st.image(
                                pdf_preview,
                                caption=f"Trang {page_number} / {pdf_total_pages}",
                            )
                    else:
                        st.warning("PDF không có trang nào.")

        # CỘT PHẢI: ĐIỀU KHIỂN NHẬN DIỆN OCR & TÓM TẮT
        with col_right:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-title">🚀 Bước 3 · Nhận diện OCR</div>',
                    unsafe_allow_html=True,
                )

                st.write(
                    "Hệ thống phát hiện vùng chữ bằng **PaddleOCR**, nhận diện từng dòng bằng **TrOCR** "
                    "và hỗ trợ hiệu chỉnh chính tả bằng **ViT5**."
                )

                ocr_mode_choice = st.radio(
                    "Chế độ nhận diện TrOCR",
                    options=[
                        "⚡ Nhanh (Beam 1 — khuyến nghị cho nhiều dòng)",
                        "🎯 Chính xác cao (Beam 4 — chậm hơn)",
                    ],
                    index=0,
                    help="Chế độ Nhanh dùng greedy decoding (num_beams=1) kết hợp KV-cache giúp nhanh hơn ~2–4× trên CPU.",
                )
                fast_mode = ocr_mode_choice.startswith("⚡")

                auto_orient = st.checkbox(
                    "Tự động xoay đúng chiều chữ bằng AI (0° / 90° / 180° / 270°)",
                    key="auto_orient_enabled",
                    help=(
                        "Khi bật, backend tự phát hiện hướng chữ và xoay lại nếu ảnh bị chụp ngang/ngược. "
                        "Khi bạn tự xoay thủ công ở khung bên trái, tùy chọn này tự động tắt để giữ nguyên góc xoay của bạn."
                    ),
                )

                if st.session_state.get("rotation_deg", 0) != 0 and not auto_orient:
                    st.caption(
                        f"Đang dùng góc xoay thủ công ({st.session_state['rotation_deg']}°) — "
                        "AI sẽ giữ nguyên chiều ảnh bạn đã chọn."
                    )

                st.write("")
                if st.button(
                    "🚀 Bắt đầu nhận diện OCR",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        with st.spinner("⏳ Đang phân tích và nhận diện chữ viết tay..."):
                            if preview_image is not None:
                                out_buf = BytesIO()
                                preview_image.save(out_buf, format="PNG")
                                upload_bytes = out_buf.getvalue()
                                upload_name = f"{file_name.rsplit('.', 1)[0]}.png"
                                upload_mime = "image/png"
                            else:
                                upload_bytes = file_bytes
                                upload_name = file_name
                                upload_mime = uploaded_file.type or "application/pdf"

                            api_response = requests.post(
                                f"{API_URL}/recognize",
                                files={"file": (upload_name, upload_bytes, upload_mime)},
                                data={
                                    "auto_orient": str(auto_orient).lower(),
                                    "fast_mode": str(fast_mode).lower(),
                                },
                                timeout=300,
                            )

                        if api_response.status_code == 200:
                            result = api_response.json()
                            faithful_text = extract_text(result, ["faithful_text"])

                            st.session_state["ocr_result"] = result
                            st.session_state["faithful_text"] = faithful_text or ""
                            st.session_state["paragraphs"] = result.get("paragraphs", [])
                            st.session_state["corrected_text"] = ""
                            st.session_state["correction_info"] = None
                            st.session_state["docx_data"] = None
                            st.session_state["txt_data"] = None
                            st.session_state["pdf_data"] = None

                            if faithful_text:
                                st.success("Nhận diện văn bản thành công!")
                                st.rerun()
                            else:
                                st.warning("API đã chạy xong nhưng chưa tìm thấy văn bản trong ảnh.")
                        elif api_response.status_code == 501:
                            st.warning("API đã tiếp nhận yêu cầu nhưng mô hình OCR chưa được tích hợp.")
                        else:
                            st.error(f"HTTP {api_response.status_code}: {api_response.text}")

                    except requests.exceptions.Timeout:
                        st.error("❌ Máy chủ xử lý quá thời gian chờ 300 giây.")
                    except requests.exceptions.RequestException as error:
                        st.error(f"❌ Không thể gửi tài liệu đến API: {error}")
                    except ValueError:
                        st.error("❌ API trả về dữ liệu JSON không hợp lệ.")

            # Tóm tắt nhanh sau khi OCR hoàn tất (giúp cột phải cân đối, giàu thông tin)
            ocr_result = st.session_state.get("ocr_result")
            if ocr_result is not None:
                pages = ocr_result.get("pages", [])
                total_lines = sum(len(p.get("line_texts", [])) for p in pages)
                ai_rot = ocr_result.get("applied_rotation", 0) or 0
                ocr_secs = ocr_result.get("ocr_seconds")
                first_page_boxes = pages[0].get("line_boxes", []) if pages else []

                with st.container(border=True):
                    st.markdown(
                        '<div class="section-title">📊 Tóm tắt kết quả</div>',
                        unsafe_allow_html=True,
                    )
                    r1c1, r1c2 = st.columns(2)
                    r1c1.metric("Số trang", ocr_result.get("page_count", len(pages) or 1))
                    r1c2.metric("Số dòng", total_lines)

                    r2c1, r2c2 = st.columns(2)
                    r2c1.metric("AI xoay", f"{ai_rot}°" if ai_rot else "Không")
                    r2c2.metric(
                        "Thời gian TrOCR",
                        f"{ocr_secs:.2f}s" if ocr_secs is not None else "—",
                    )

                    if ai_rot:
                        st.info(f"AI đã tự xoay ảnh {ai_rot}° ngược chiều kim đồng hồ để đọc đúng chiều chữ.")

                    if preview_image is not None and first_page_boxes:
                        with st.expander("🔍 Xem khung tách dòng đã phát hiện"):
                            overlay_img = draw_line_boxes_overlay(
                                preview_image, first_page_boxes, ai_rotation=ai_rot
                            )
                            st.image(
                                overlay_img,
                                caption=f"Phát hiện {len(first_page_boxes)} dòng (số thứ tự đọc 1 → {len(first_page_boxes)})",
                            )

                    all_lines = [
                        line for p in pages for line in p.get("line_texts", []) if line.strip()
                    ]
                    if all_lines:
                        with st.expander("Xem từng dòng đã nhận diện"):
                            for idx, line in enumerate(all_lines, 1):
                                st.markdown(f"**{idx}.** {line}")

        # =================================================
        # 9. BƯỚC 4: SO SÁNH KẾT QUẢ TROCR & HIỆU CHỈNH VIT5
        # =================================================

        if st.session_state.get("ocr_result") is not None:
            st.divider()
            st.markdown("### 🧠 Bước 4 · Kết quả nhận diện & Hiệu chỉnh AI")
            st.caption(
                "Bản gốc TrOCR được giữ nguyên để đối chiếu; bạn có thể chạy ViT5 để gợi ý hiệu chỉnh chính tả."
            )

            result_left, result_right = st.columns(2, gap="large")

            # CỘT TRÁI: KẾT QUẢ TROCR (FAITHFUL OCR)
            with result_left:
                with st.container(border=True):
                    st.markdown('<span class="model-tag">TrOCR</span>', unsafe_allow_html=True)
                    st.markdown("#### Văn bản gốc (Faithful OCR)")
                    st.caption("Kết quả đọc trung thực từng dòng từ ảnh gốc.")

                    if st.session_state["faithful_text"]:
                        st.text_area(
                            "Nội dung TrOCR (có thể chỉnh sửa):",
                            key="faithful_text",
                            height=300,
                        )
                        st.download_button(
                            "📥 Tải kết quả TrOCR (.txt)",
                            data=st.session_state["faithful_text"],
                            file_name=f"{file_name.rsplit('.', 1)[0]}_trocr.txt",
                            mime="text/plain",
                            use_container_width=True,
                            key="download_trocr",
                        )
                    else:
                        st.warning("Chưa có văn bản nhận diện TrOCR.")

            # CỘT PHẢI: HIỆU CHỈNH VIT5
            with result_right:
                with st.container(border=True):
                    st.markdown(
                        '<span class="model-tag model-tag-vit5">ViT5 Correction</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("#### Văn bản sau hiệu chỉnh (AI)")
                    st.caption("Giữ nguyên số, tên riêng và chữ viết tắt bạn đánh dấu bảo vệ.")

                    with st.expander("🛡️ Từ khóa cần bảo vệ (tự động + tùy chọn bổ sung)"):
                        st.caption(
                            "Hệ thống đã **tự động bảo vệ** số, chữ viết tắt in hoa và tên riêng tiếng Việt phổ biến. "
                            "Chỉ cần nhập thêm bên dưới nếu muốn khóa thêm từ đặc biệt (không phân biệt hoa/thường)."
                        )
                        protected_names_input = st.text_input(
                            "Tên riêng bổ sung (ngăn cách bằng dấu phẩy)",
                            placeholder="Ví dụ: Max, Ngô khánh Ly",
                        )
                        protected_numbers_input = st.text_input(
                            "Số bổ sung (ngăn cách bằng dấu phẩy)",
                            placeholder="Ví dụ: 2026, 150000",
                        )
                        protected_abbreviations_input = st.text_input(
                            "Chữ viết tắt bổ sung (ngăn cách bằng dấu phẩy)",
                            placeholder="Ví dụ: UBND, TP.HCM",
                        )

                    if st.button(
                        "✨ Chạy hiệu chỉnh ViT5",
                        type="primary",
                        use_container_width=True,
                        disabled=not bool(st.session_state.get("faithful_text", "").strip()),
                    ):
                        try:
                            protected_names = [
                                item.strip()
                                for item in protected_names_input.split(",")
                                if item.strip()
                            ]
                            protected_numbers = [
                                item.strip()
                                for item in protected_numbers_input.split(",")
                                if item.strip()
                            ]
                            protected_abbreviations = [
                                item.strip()
                                for item in protected_abbreviations_input.split(",")
                                if item.strip()
                            ]

                            correction_payload = {
                                "faithful_text": st.session_state["faithful_text"],
                                "protected_numbers": protected_numbers,
                                "protected_names": protected_names,
                                "protected_abbreviations": protected_abbreviations,
                            }

                            with st.spinner("ViT5 đang phân tích và hiệu chỉnh văn bản..."):
                                correction_response = requests.post(
                                    f"{API_URL}/correct",
                                    json=correction_payload,
                                    timeout=300,
                                )

                            if correction_response.status_code == 200:
                                correction_result = correction_response.json()
                                st.session_state["corrected_text"] = (
                                    correction_result.get("corrected_text") or ""
                                )
                                st.session_state["correction_info"] = correction_result

                                if correction_result.get("correction_applied"):
                                    st.success("Hiệu chỉnh thành công và đã vượt qua kiểm tra an toàn.")
                                else:
                                    st.warning(
                                        "Kết quả hiệu chỉnh chưa đạt kiểm tra; hệ thống giữ nguyên văn bản OCR gốc."
                                    )
                            else:
                                st.session_state["corrected_text"] = ""
                                st.session_state["correction_info"] = None
                                st.error(
                                    f"ViT5 API lỗi HTTP {correction_response.status_code}: "
                                    f"{correction_response.text}"
                                )
                        except requests.exceptions.Timeout:
                            st.error("ViT5 xử lý quá thời gian chờ 300 giây.")
                        except requests.exceptions.RequestException as error:
                            st.error(f"Không thể kết nối API ViT5: {error}")
                        except ValueError:
                            st.error("API ViT5 trả về dữ liệu JSON không hợp lệ.")

                    correction_info = st.session_state.get("correction_info")
                    if correction_info:
                        if correction_info.get("correction_applied"):
                            st.success("Bản hiệu chỉnh đã được chấp nhận.")
                        else:
                            st.warning(
                                correction_info.get(
                                    "message",
                                    "Kết quả không đạt kiểm tra. Giữ văn bản OCR gốc.",
                                )
                            )

                        protected_list = correction_info.get("protected_terms", [])
                        if protected_list:
                            unique_prot = list(dict.fromkeys(protected_list))
                            st.caption("🛡️ Đang bảo vệ: " + ", ".join(f"`{t}`" for t in unique_prot))

                        changes = correction_info.get("changes", [])
                        if changes:
                            with st.expander(f"🔎 Xem {len(changes)} điểm ViT5 đã chỉnh sửa"):
                                for ch in changes:
                                    orig_s = ch.get("original", "")
                                    corr_s = ch.get("corrected", "")
                                    if orig_s.strip() or corr_s.strip():
                                        st.markdown(f"- `{orig_s}` → **`{corr_s}`**")

                        validation_errors = correction_info.get("validation_errors", [])
                        if validation_errors:
                            with st.expander("Xem chi tiết cảnh báo kiểm tra"):
                                st.json(validation_errors)

                        if st.session_state["corrected_text"]:
                            st.text_area(
                                "Nội dung ViT5 (có thể chỉnh sửa):",
                                key="corrected_text",
                                height=220,
                            )
                            st.download_button(
                                "📥 Tải kết quả ViT5 (.txt)",
                                data=st.session_state["corrected_text"],
                                file_name=f"{file_name.rsplit('.', 1)[0]}_vit5.txt",
                                mime="text/plain",
                                use_container_width=True,
                                key="download_vit5",
                            )
                    else:
                        st.info("Nhấn **Chạy hiệu chỉnh ViT5** ở trên để cải thiện chính tả văn bản.")

            # =================================================
            # 10. XUẤT TÀI LIỆU (DOCX / TXT / PDF / TỔNG HỢP)
            # =================================================

            paragraphs = st.session_state.get("paragraphs", [])
            corrected_text = st.session_state.get("corrected_text", "")
            correction_info = st.session_state.get("correction_info")

            # Chỉ dùng bản ViT5 khi backend chấp nhận
            use_corrected = (
                bool(corrected_text.strip())
                and correction_info is not None
                and correction_info.get("correction_applied", False)
            )

            if use_corrected:
                corrected_lines = [
                    line.strip()
                    for line in corrected_text.splitlines()
                    if line.strip()
                ]
                original_groups = [
                    group for group in paragraphs if isinstance(group, list) and group
                ]

                if original_groups and corrected_lines:
                    group_weights = [len(group) for group in original_groups]
                    total_weight = sum(group_weights)
                    export_paragraphs = []
                    start_index = 0
                    accumulated_weight = 0

                    for group_index, group in enumerate(original_groups):
                        accumulated_weight += group_weights[group_index]
                        if group_index == len(original_groups) - 1:
                            end_index = len(corrected_lines)
                        else:
                            end_index = round(
                                len(corrected_lines) * accumulated_weight / total_weight
                            )

                        group_lines = corrected_lines[start_index:end_index]
                        start_index = end_index

                        corrected_group = []
                        for line_index, line in enumerate(group_lines):
                            template = group[min(line_index, len(group) - 1)]
                            corrected_item = (
                                template.copy() if isinstance(template, dict) else {}
                            )
                            corrected_item["text_chuan"] = line
                            corrected_group.append(corrected_item)

                        if corrected_group:
                            export_paragraphs.append(corrected_group)
                elif corrected_lines:
                    export_paragraphs = [[{"text_chuan": line} for line in corrected_lines]]
                else:
                    export_paragraphs = paragraphs
            else:
                export_paragraphs = paragraphs

            if export_paragraphs or (
                st.session_state["faithful_text"] and st.session_state["corrected_text"]
            ):
                st.divider()
                with st.container(border=True):
                    st.markdown(
                        '<div class="section-title">📄 Xuất tài liệu hoàn chỉnh</div>',
                        unsafe_allow_html=True,
                    )

                    if use_corrected:
                        st.success("Nguồn xuất: Văn bản **ViT5** đã vượt qua kiểm tra.")
                    else:
                        st.info("Nguồn xuất: Văn bản **OCR gốc (TrOCR)**.")

                    if export_paragraphs:
                        export_col1, export_col2, export_col3 = st.columns(3)

                        with export_col1:
                            if st.button("📄 Tạo file DOCX", use_container_width=True, key="create_docx"):
                                try:
                                    with st.spinner("Đang tạo file DOCX..."):
                                        st.session_state["docx_data"] = export_document(
                                            endpoint="docx",
                                            paragraphs=export_paragraphs,
                                            title="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT",
                                        )
                                    st.success("Đã tạo DOCX!")
                                except Exception as error:
                                    st.error(f"Không thể xuất DOCX: {error}")

                            if st.session_state.get("docx_data") is not None:
                                st.download_button(
                                    "📥 Tải DOCX",
                                    data=st.session_state["docx_data"],
                                    file_name=f"{file_name.rsplit('.', 1)[0]}.docx",
                                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                    use_container_width=True,
                                    key="download_export_docx",
                                )

                        with export_col2:
                            if st.button("📝 Tạo file TXT", use_container_width=True, key="create_txt"):
                                try:
                                    with st.spinner("Đang tạo file TXT..."):
                                        st.session_state["txt_data"] = export_document(
                                            endpoint="txt",
                                            paragraphs=export_paragraphs,
                                            title="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT",
                                        )
                                    st.success("Đã tạo TXT!")
                                except Exception as error:
                                    st.error(f"Không thể xuất TXT: {error}")

                            if st.session_state.get("txt_data") is not None:
                                st.download_button(
                                    "📥 Tải TXT",
                                    data=st.session_state["txt_data"],
                                    file_name=f"{file_name.rsplit('.', 1)[0]}.txt",
                                    mime="text/plain",
                                    use_container_width=True,
                                    key="download_export_txt",
                                )

                        with export_col3:
                            if st.button("📕 Tạo file PDF", use_container_width=True, key="create_pdf"):
                                try:
                                    with st.spinner("Đang tạo file PDF..."):
                                        st.session_state["pdf_data"] = export_document(
                                            endpoint="pdf",
                                            paragraphs=export_paragraphs,
                                            title="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT",
                                        )
                                    st.success("Đã tạo PDF!")
                                except Exception as error:
                                    st.error(f"Không thể xuất PDF: {error}")

                            if st.session_state.get("pdf_data") is not None:
                                st.download_button(
                                    "📥 Tải PDF",
                                    data=st.session_state["pdf_data"],
                                    file_name=f"{file_name.rsplit('.', 1)[0]}.pdf",
                                    mime="application/pdf",
                                    use_container_width=True,
                                    key="download_export_pdf",
                                )

                    if (
                        st.session_state["faithful_text"]
                        and st.session_state["corrected_text"]
                    ):
                        st.write("")
                        combined_text = (
                            "VIETNAMESE HANDWRITING OCR\n"
                            "==========================\n\n"
                            "1. FAITHFUL OCR - TROCR\n"
                            "--------------------------\n"
                            + st.session_state["faithful_text"]
                            + "\n\n"
                            "2. CORRECTED TEXT - VIT5\n"
                            "--------------------------\n"
                            + st.session_state["corrected_text"]
                        )
                        st.download_button(
                            "📦 Tải cả 2 bản đối chiếu TrOCR + ViT5 (.txt)",
                            data=combined_text,
                            file_name=f"{file_name.rsplit('.', 1)[0]}_all_results.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )

else:
    render_stepper(1)
    st.markdown(
        """
<div class="empty-state">
    <div style="font-size:44px;">📄</div>
    <h3>Sẵn sàng nhận diện tài liệu của bạn</h3>
    <p>Hãy tải một ảnh chụp (PNG/JPG) hoặc file PDF chữ viết tay tiếng Việt ở mục trên để bắt đầu.</p>
</div>
""",
        unsafe_allow_html=True,
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()
st.markdown(
    '<div class="footer-note">Vietnamese Handwriting OCR · TrOCR + PaddleOCR + ViT5</div>',
    unsafe_allow_html=True,
)
