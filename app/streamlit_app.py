import streamlit as st
import requests
import fitz
import hashlib
from PIL import Image
from io import BytesIO

# =====================================================
# 1. CẤU HÌNH HỆ THỐNG
# =====================================================

st.set_page_config(
    page_title="Vietnamese Handwriting OCR",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"
MAX_FILE_SIZE = 10 * 1024 * 1024

# =====================================================
# 2. DARK MODE CSS
# =====================================================

st.markdown("""
<style>
    /* Toàn bộ giao diện */
    .stApp {
        background: linear-gradient(135deg, #080d1b 0%, #10172b 55%, #111827 100%);
        color: #e5e7eb;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0b1120;
        border-right: 1px solid #26334d;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f1f5f9;
    }

    /* Tiêu đề */
    h1, h2, h3 {
        color: #f8fafc !important;
    }

    p, label, span {
        color: #cbd5e1;
    }

    /* Các khung nội dung */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(20, 30, 50, 0.75);
        border: 1px solid #334155 !important;
        border-radius: 16px !important;
    }

    /* Nút bấm */
    .stButton > button {
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        color: white !important;
        border: none;
        border-radius: 10px;
        height: 3rem;
        font-weight: 700;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        border: none;
        transform: translateY(-2px);
    }

    /* Nút tải xuống */
    .stDownloadButton > button {
        background: #172554;
        color: #93c5fd !important;
        border: 1px solid #2563eb;
        border-radius: 9px;
        font-weight: 600;
    }

    /* Khu vực tải file */
    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.5);
        border: 1px dashed #64748b;
        border-radius: 12px;
        padding: 12px;
    }

    /* Text area */
    .stTextArea textarea {
        background: #0b1220 !important;
        color: #e2e8f0 !important;
        border: 1px solid #475569 !important;
        border-radius: 10px !important;
        line-height: 1.7;
    }

    /* Thông tin metric */
    [data-testid="stMetric"] {
        background: #111c32;
        padding: 15px;
        border: 1px solid #334155;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #60a5fa !important;
    }

    /* Thông báo */
    [data-testid="stAlert"] {
        border-radius: 10px;
    }

    /* Đường phân cách */
    hr {
        border-color: #334155;
    }

    /* Header tùy chỉnh */
    .hero {
        background: linear-gradient(120deg, #172554, #312e81, #164e63);
        border: 1px solid #475569;
        border-radius: 18px;
        padding: 28px;
        margin-bottom: 25px;
    }

    .hero-title {
        color: #ffffff !important;
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        color: #cbd5e1 !important;
        font-size: 15px;
        margin-bottom: 0;
    }

    .section-title {
        color: #93c5fd !important;
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    .result-tag {
        display: inline-block;
        background: #172554;
        color: #60a5fa;
        border: 1px solid #2563eb;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .result-tag-vit5 {
        background: #2e1065;
        color: #c4b5fd;
        border-color: #7c3aed;
    }

    .small-note {
        color: #94a3b8;
        font-size: 12px;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HÀM HỖ TRỢ
# =====================================================

def extract_text(data, keys):
    """
    Lấy văn bản từ các trường có thể có trong JSON API.
    Hỗ trợ cả trường hợp kết quả nằm trong object.
    """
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
    return hashlib.md5(
        file_name.encode("utf-8") + file_bytes
    ).hexdigest()
def export_document(endpoint, paragraphs, title):
    """
    Gửi dữ liệu các đoạn văn đến API để xuất tài liệu.
    """
    response = requests.post(
        f"{API_URL}/export/{endpoint}",
        json={
            "paragraphs": paragraphs,
            "title": title
        },
        timeout=120
    )

    if response.status_code == 200:
        return response.content

    raise Exception(
        f"API xuất tài liệu lỗi HTTP {response.status_code}: "
        f"{response.text}"
    )

# =====================================================
# 4. SIDEBAR - TRẠNG THÁI HỆ THỐNG
# =====================================================

with st.sidebar:

    st.markdown("## ⚙️ SYSTEM STATUS")
    st.caption("Vietnamese Handwriting OCR")

    st.divider()

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        if response.status_code == 200:

            health_data = response.json()

            st.success("🟢 API SERVER ONLINE")

            with st.container(border=True):

                st.markdown("### 🤖 AI Models")

                if health_data.get("ocr_ready"):
                    st.success("TrOCR: READY")
                else:
                    st.warning("TrOCR: NOT READY")

                if health_data.get("correction_ready"):
                    if health_data.get("correction_loaded"):
                        st.success("ViT5: LOADED")
                    else:
                        st.info("ViT5: READY - CHUA TAI")
                else:
                    st.warning("ViT5: NOT READY")

        else:
            st.error("🔴 API SERVER ERROR")

    except requests.exceptions.RequestException:
        st.error("🔴 API DISCONNECTED")
        st.caption(f"Địa chỉ: {API_URL}")

    st.divider()

    st.markdown("### 📌 HƯỚNG DẪN")

    st.markdown("""
    **Bước 1:** Tải ảnh hoặc PDF lên.

    **Bước 2:** Kiểm tra bản xem trước.

    **Bước 3:** Nhấn nút nhận diện.

    **Bước 4:** So sánh kết quả TrOCR và ViT5.

    **Bước 5:** Chỉnh sửa và tải văn bản.
    """)

    st.divider()

    st.markdown("### 📂 SUPPORTED FILES")

    st.markdown("""
    - PNG
    - JPG / JPEG
    - PDF
    """)

    st.caption("Maximum file size: 10 MB")

    st.divider()

    st.markdown("""
    <div style="text-align:center;color:#64748b;font-size:11px;">
        VIETNAMESE HANDWRITING OCR<br>
        STREAMLIT INTERFACE<br>
        VERSION 2.0
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 5. HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">
        📝 Vietnamese Handwriting OCR
    </div>
    <div class="hero-subtitle">
        AI-powered Vietnamese Handwriting Recognition
        & Text Correction System
    </div>
    <br>
    <span style="
        background:#0f172a;
        color:#67e8f9;
        padding:7px 13px;
        border-radius:20px;
        font-size:12px;
        border:1px solid #155e75;
    ">
        ✦ TrOCR + ViT5 Integration
    </span>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 6. TẢI TÀI LIỆU
# =====================================================

with st.container(border=True):

    st.markdown(
        '<div class="section-title">📤 01. UPLOAD DOCUMENT</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Chọn hoặc kéo thả tài liệu vào đây",
        type=["png", "jpg", "jpeg", "pdf"],
        help="Hỗ trợ ảnh PNG, JPG, JPEG và PDF. Tối đa 10 MB."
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

    # Reset kết quả nếu người dùng tải file mới
    if st.session_state.get("file_signature") != signature:

        st.session_state["file_signature"] = signature
        st.session_state["ocr_result"] = None
        st.session_state["faithful_text"] = ""
        st.session_state["corrected_text"] = ""
        st.session_state["correction_info"] = None
        st.session_state["paragraphs"] = []

        # Xóa các tài liệu đã xuất từ file trước
        st.session_state["docx_data"] = None
        st.session_state["txt_data"] = None
        st.session_state["pdf_data"] = None

    if file_size == 0:

        st.error("❌ File không có dữ liệu.")

    elif file_size > MAX_FILE_SIZE:

        st.error("❌ File vượt quá dung lượng tối đa 10 MB.")

    else:

        # -------------------------------------------------
        # 8. THÔNG TIN TÀI LIỆU
        # -------------------------------------------------

        st.markdown("### 📊 DOCUMENT INFORMATION")

        m1, m2, m3 = st.columns([2, 1, 1])

        with m1:
            st.caption("📄 TÊN TÀI LIỆU")
            st.markdown(f"**{file_name}**")

        with m2:
            st.caption("🗂️ ĐỊNH DẠNG")
            st.markdown(f"**{file_extension.upper()}**")

        with m3:
            st.caption("💾 DUNG LƯỢNG")
            st.markdown(f"**{file_size / (1024 * 1024):.2f} MB**")
        st.write("")

        # -------------------------------------------------
        # 9. XEM TRƯỚC VÀ NHẬN DIỆN
        # -------------------------------------------------

        col_left, col_right = st.columns(
            [1.1, 1],
            gap="large"
        )

        # =============================================
        # CỘT TRÁI: PREVIEW
        # =============================================

        with col_left:

            with st.container(border=True):

                st.markdown(
                    '<div class="section-title">🖼️ 02. DOCUMENT PREVIEW</div>',
                    unsafe_allow_html=True
                )

                try:

                    if file_extension in ["png", "jpg", "jpeg"]:

                        image = Image.open(BytesIO(file_bytes))

                        st.image(
                            image,
                            caption=(
                                f"Original size: "
                                f"{image.width} × {image.height} px"
                            ),
                            use_container_width=True
                        )

                    elif file_extension == "pdf":

                        pdf_document = fitz.open(
                            stream=file_bytes,
                            filetype="pdf"
                        )

                        total_pages = len(pdf_document)

                        if total_pages > 0:

                            page_number = st.number_input(
                                "📑 Chọn trang PDF",
                                min_value=1,
                                max_value=total_pages,
                                value=1,
                                step=1
                            )

                            page = pdf_document.load_page(
                                int(page_number) - 1
                            )

                            pix = page.get_pixmap(
                                matrix=fitz.Matrix(1.5, 1.5),
                                alpha=False
                            )

                            preview_image = Image.open(
                                BytesIO(pix.tobytes("png"))
                            )

                            st.image(
                                preview_image,
                                caption=(
                                    f"Page {page_number} / {total_pages}"
                                ),
                                use_container_width=True
                            )

                        else:
                            st.warning("PDF không có trang nào.")

                        pdf_document.close()

                except Exception as error:

                    st.error(
                        f"Không thể xem trước tài liệu: {error}"
                    )

        # =============================================
        # CỘT PHẢI: OCR PROCESSING
        # =============================================

        with col_right:

            with st.container(border=True):

                st.markdown(
                    '<div class="section-title">🚀 03. AI PROCESSING</div>',
                    unsafe_allow_html=True
                )

                st.markdown("""
                Hệ thống sử dụng mô hình AI để nhận diện chữ viết tay
                và hỗ trợ hiệu chỉnh nội dung văn bản.
                """)

                st.info(
                    "TrOCR thực hiện nhận diện chữ viết tay. "
                    "ViT5 hỗ trợ hiệu chỉnh văn bản sau nhận diện."
                )

                if st.button(
                    "🚀 START OCR RECOGNITION",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "⏳ AI đang phân tích tài liệu..."
                        ):

                            api_response = requests.post(
                                f"{API_URL}/recognize",
                                files={
                                    "file": (
                                        file_name,
                                        file_bytes,
                                        uploaded_file.type
                                    )
                                },
                                timeout=300
                            )

                        
                        if api_response.status_code == 200:

                            result = api_response.json()

                            faithful_text = extract_text(
                                result,
                                ["faithful_text"]
                            )

                            st.session_state["ocr_result"] = result
                            st.session_state["faithful_text"] = faithful_text or ""
                            st.session_state["paragraphs"] = result.get("paragraphs", [])

                            # /recognize chỉ thực hiện nhận diện OCR.
                            # ViT5 được gọi riêng qua /correct.
                            st.session_state["corrected_text"] = ""
                            st.session_state["correction_info"] = None

                            if faithful_text:
                                st.success("Nhận diện văn bản thành công!")
                            else:
                                st.warning("API chưa trả về faithful_text.")

                        elif api_response.status_code == 501:

                            st.warning(
                                "API đã tiếp nhận yêu cầu nhưng mô hình OCR "
                                "chưa được tích hợp."
                            )

                        else:

                            st.error(
                                f"HTTP {api_response.status_code}: "
                                f"{api_response.text}"
                            )

                    except requests.exceptions.Timeout:

                        st.error(
                            "❌ Máy chủ xử lý quá thời gian chờ 60 giây."
                        )

                    except requests.exceptions.RequestException as error:

                        st.error(
                            f"❌ Không thể gửi tài liệu đến API: {error}"
                        )

                    except ValueError:

                        st.error(
                            "❌ API trả về dữ liệu JSON không hợp lệ."
                        )

        # =================================================
        # 10. HIỂN THỊ KẾT QUẢ TROCR VÀ VIT5
        # =================================================

        if st.session_state.get("ocr_result") is not None:

            st.divider()

            st.markdown("## 🧠 AI RECOGNITION RESULTS")

            st.markdown("""
            <p style="color:#94a3b8;">
                So sánh văn bản nhận diện ban đầu và văn bản
                sau khi được mô hình hiệu chỉnh.
            </p>
            """, unsafe_allow_html=True)
            # =================================================
            # GỌI ViT5 HIỆU CHỈNH VĂN BẢN
            # =================================================

            st.markdown("### 🟣 04. VIT5 TEXT CORRECTION")

            st.caption(
                "Văn bản nhận diện ban đầu từ mô hình "
                "TrOCR đã fine-tune cho chữ viết tay tiếng Việt."
            )

            protected_col1, protected_col2 = st.columns(2)

            with protected_col1:

                protected_names_input = st.text_input(
                    "Tên riêng cần bảo vệ",
                    placeholder="Nhập các tên riêng "
                )

                protected_numbers_input = st.text_input(
                    "Số cần bảo vệ",
                    placeholder="Nhập các số "
                )

            with protected_col2:

                protected_abbreviations_input = st.text_input(
                    "Chữ viết tắt cần bảo vệ",
                    placeholder="Nhập các chữ viết tắt "
                )

            st.info(
                "ViT5 sẽ nhận văn bản OCR gốc từ TrOCR, "
                "sau đó kiểm tra kết quả trước khi chấp nhận."
            )

            if st.button(
                "🟣 START VIT5 CORRECTION",
                type="primary",
                use_container_width=True,
                disabled=not bool(
                    st.session_state.get("faithful_text", "").strip()
                )
            ):

                try:

                    # Chuyển các chuỗi nhập vào thành danh sách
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

                    # Chuẩn bị dữ liệu gửi đến FastAPI
                    correction_payload = {
                        "faithful_text": st.session_state["faithful_text"],
                        "protected_numbers": protected_numbers,
                        "protected_names": protected_names,
                        "protected_abbreviations": protected_abbreviations
                    }

                    with st.spinner(
                        "ViT5 đang phân tích và hiệu chỉnh văn bản..."
                    ):

                        correction_response = requests.post(
                            f"{API_URL}/correct",
                            json=correction_payload,
                            timeout=300
                        )

                    if correction_response.status_code == 200:

                        correction_result = correction_response.json()

                        st.session_state["corrected_text"] = (
                            correction_result.get("corrected_text") or ""
                        )

                        st.session_state["correction_info"] = correction_result

                        if correction_result.get("correction_applied"):

                            st.success(
                                "ViT5 đã hiệu chỉnh và kết quả vượt qua "
                                "các bước kiểm tra hiện tại."
                            )

                        else:

                            st.warning(
                                "ViT5 không được chấp nhận kết quả. "
                                "Hệ thống giữ lại văn bản OCR gốc."
                            )

                    else:

                        st.session_state["corrected_text"] = ""
                        st.session_state["correction_info"] = None

                        st.error(
                            f"ViT5 API lỗi HTTP "
                            f"{correction_response.status_code}: "
                            f"{correction_response.text}"
                        )

                except requests.exceptions.Timeout:

                    st.error(
                        "ViT5 xử lý quá thời gian chờ 300 giây."
                    )

                except requests.exceptions.RequestException as error:

                    st.error(
                        f"Không thể kết nối API ViT5: {error}"
                    )

                except ValueError:

                    st.error(
                        "API ViT5 trả về dữ liệu JSON không hợp lệ."
                    )

            result_left, result_right = st.columns(
                2,
                gap="large"
            )

            # =============================================
            # KẾT QUẢ TROCR
            # =============================================

            with result_left:

                with st.container(border=True):

                    st.markdown(
                        '<span class="result-tag">TR OCR</span>',
                        unsafe_allow_html=True
                    )

                    st.markdown("### 🔵 Faithful OCR")

                    st.caption(
                        "Văn bản nhận diện ban đầu từ mô hình TrOCR."
                    )

                    if st.session_state["faithful_text"]:

                        st.text_area(
                            "Kết quả TrOCR (có thể chỉnh sửa):",
                            key="faithful_text",
                            height=320
                        )

                        st.download_button(
                            "📥 DOWNLOAD TROCR (.TXT)",
                            data=st.session_state["faithful_text"],
                            file_name=(
                                f"{file_name.rsplit('.', 1)[0]}_trocr.txt"
                            ),
                            mime="text/plain",
                            use_container_width=True,
                            key="download_trocr"
                        )

                    else:

                        st.warning(
                            "Chưa có văn bản nhận diện TrOCR."
                        )

            # =============================================
            # KẾT QUẢ VIT5
            # =============================================

            with result_right:

                with st.container(border=True):

                    st.markdown(
                        '<span class="result-tag result-tag-vit5">'
                        'VIT5 CORRECTION</span>',
                        unsafe_allow_html=True
                    )

                    st.markdown("### 🟣 Corrected Text")

                    st.caption(
                        "Văn bản sau khi được mô hình ViT5 hiệu chỉnh."
                    )
                    correction_info = st.session_state.get("correction_info")

                    if correction_info:

                        if correction_info.get("correction_applied"):
                            st.success("Kết quả hiệu chỉnh đã được chấp nhận.")

                        else:
                            st.warning(
                                correction_info.get(
                                    "message",
                                    "Kết quả không đạt kiểm tra. Giữ văn bản OCR gốc."
                                )
                            )

                        validation_errors = correction_info.get(
                            "validation_errors", []
                        )

                        if validation_errors:
                            with st.expander("Xem chi tiết cảnh báo kiểm tra"):
                                st.json(validation_errors)

                        if st.session_state["corrected_text"]:

                            st.text_area(
                            "Kết quả ViT5 (có thể chỉnh sửa):",
                            key="corrected_text",
                            height=320
                        )

                        st.download_button(
                            "📥 DOWNLOAD VIT5 (.TXT)",
                            data=st.session_state["corrected_text"],
                            file_name=(
                                f"{file_name.rsplit('.', 1)[0]}_vit5.txt"
                            ),
                            mime="text/plain",
                            use_container_width=True,
                            key="download_vit5"
                        )

                    else:

                        st.warning(
                            "Chưa có kết quả hiệu chỉnh ViT5 từ API."
                        )

                        st.caption(
                            "Kiểm tra backend đã tích hợp mô hình ViT5 "
                            "và trả về trường corrected_text hay chưa."
                        )

            # =================================================
            # 11. TẢI CẢ HAI KẾT QUẢ
            # =================================================

            if (
                st.session_state["faithful_text"]
                and st.session_state["corrected_text"]
            ):

                st.divider()

                st.markdown("### 📦 EXPORT RESULTS")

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
                    "📥 DOWNLOAD ALL RESULTS (.TXT)",
                    data=combined_text,
                    file_name=(
                        f"{file_name.rsplit('.', 1)[0]}_all_results.txt"
                    ),
                    mime="text/plain",
                    use_container_width=True,
                    type="primary"
                )

            # =================================================
            # 12. EXPORT DOCUMENTS
            # =================================================

            paragraphs = st.session_state.get("paragraphs", [])
            corrected_text = st.session_state.get("corrected_text", "")
            correction_info = st.session_state.get("correction_info")

            # Chỉ sử dụng kết quả ViT5 khi được backend chấp nhận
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

                # Giữ cấu trúc đoạn gốc từ reconstruction.
                # Phân phối các dòng ViT5 vào từng đoạn theo số dòng
                # tương ứng của đoạn OCR ban đầu.
                original_groups = [
                    group for group in paragraphs
                    if isinstance(group, list) and group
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
                                len(corrected_lines)
                                * accumulated_weight
                                / total_weight
                            )

                        group_lines = corrected_lines[start_index:end_index]
                        start_index = end_index

                        corrected_group = []

                        for line_index, line in enumerate(group_lines):
                            # Giữ metadata của dòng gốc (ví dụ thông tin
                            # tiêu đề/thứ tự), chỉ thay nội dung văn bản.
                            template = group[min(line_index, len(group) - 1)]
                            corrected_item = (
                                template.copy()
                                if isinstance(template, dict)
                                else {}
                            )
                            corrected_item["text_chuan"] = line
                            corrected_group.append(corrected_item)

                        if corrected_group:
                            export_paragraphs.append(corrected_group)

                elif corrected_lines:
                    # Không có cấu trúc đoạn gốc: xuất thành một đoạn.
                    export_paragraphs = [
                        [{"text_chuan": line} for line in corrected_lines]
                    ]
                else:
                    export_paragraphs = paragraphs
            else:
                export_paragraphs = paragraphs

            if export_paragraphs:

                st.divider()
                st.markdown("### 📄 EXPORT DOCUMENT")

                if use_corrected:
                    st.success("Đang xuất văn bản ViT5 đã được chấp nhận.")
                else:
                    st.info("Đang xuất văn bản OCR gốc từ TrOCR.")

                export_col1, export_col2, export_col3 = st.columns(3)

                # ---------------------------------------------
                # EXPORT DOCX
                # ---------------------------------------------

                with export_col1:

                    if st.button(
                        "📄 TẠO DOCX",
                        use_container_width=True,
                        key="create_docx"
                    ):
                        try:
                            with st.spinner("Đang tạo file DOCX..."):

                                st.session_state["docx_data"] = export_document(
                                    endpoint="docx",
                                    paragraphs=export_paragraphs,
                                    title="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT"
                                )

                            st.success("Đã tạo DOCX thành công!")

                        except Exception as error:
                            st.error(f"Không thể xuất DOCX: {error}")

                    if st.session_state.get("docx_data") is not None:

                        st.download_button(
                            "📥 DOWNLOAD DOCX",
                            data=st.session_state["docx_data"],
                            file_name=f"{file_name.rsplit('.', 1)[0]}.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                            key="download_export_docx"
                        )

                # ---------------------------------------------
                # EXPORT TXT
                # ---------------------------------------------

                with export_col2:

                    if st.button(
                        "📝 TẠO TXT",
                        use_container_width=True,
                        key="create_txt"
                    ):
                        try:
                            with st.spinner("Đang tạo file TXT..."):

                                st.session_state["txt_data"] = export_document(
                                    endpoint="txt",
                                    paragraphs=export_paragraphs,
                                    title="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT"
                                )

                            st.success("Đã tạo TXT thành công!")

                        except Exception as error:
                            st.error(f"Không thể xuất TXT: {error}")

                    if st.session_state.get("txt_data") is not None:

                        st.download_button(
                            "📥 DOWNLOAD TXT",
                            data=st.session_state["txt_data"],
                            file_name=f"{file_name.rsplit('.', 1)[0]}.txt",
                            mime="text/plain",
                            use_container_width=True,
                            key="download_export_txt"
                        )

                # ---------------------------------------------
                # EXPORT PDF
                # ---------------------------------------------

                with export_col3:

                    if st.button(
                        "📕 TẠO PDF",
                        use_container_width=True,
                        key="create_pdf"
                    ):
                        try:
                            with st.spinner("Đang tạo file PDF..."):

                                st.session_state["pdf_data"] = export_document(
                                    endpoint="pdf",
                                    paragraphs=export_paragraphs,
                                    title="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT"
                                )

                            st.success("Đã tạo PDF thành công!")

                        except Exception as error:
                            st.error(f"Không thể xuất PDF: {error}")

                    if st.session_state.get("pdf_data") is not None:

                        st.download_button(
                            "📥 DOWNLOAD PDF",
                            data=st.session_state["pdf_data"],
                            file_name=f"{file_name.rsplit('.', 1)[0]}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key="download_export_pdf"
                        )

else:

    st.markdown("""
    <div style="
        margin-top:25px;
        padding:35px;
        text-align:center;
        background:#111c32;
        border:1px dashed #475569;
        border-radius:16px;
    ">
        <div style="font-size:45px;">📄</div>
        <h3 style="color:#e2e8f0;">Ready to process your document?</h3>
        <p style="color:#94a3b8;">
            Upload a handwritten Vietnamese document
            to start AI recognition.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#64748b;
    font-size:12px;
    padding:10px;
">
    📝 VIETNAMESE HANDWRITING OCR
    &nbsp; | &nbsp;
    POWERED BY TrOCR & ViT5
    <br><br>
    AI DOCUMENT RECOGNITION SYSTEM
</div>
""", unsafe_allow_html=True)
