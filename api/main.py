import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import fitz
from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from src.pipeline import run_pipeline
from src.correction.vit5 import ControlledCorrector
from modules.export_document import xuat_docx, xuat_txt, xuat_pdf

# Đường dẫn thư mục bàn giao của TV1 và TV2
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HANDOFF_DIR = PROJECT_ROOT / "handoff_tv3"
HANDOFF_SRC = HANDOFF_DIR / "src"

# Cho phép Python tìm các module trong handoff_tv3/src
if str(HANDOFF_SRC) not in sys.path:
    sys.path.insert(0, str(HANDOFF_SRC))

from recognize_lines import LineRecognizer

# =====================================================
# 1. CẤU HÌNH
# =====================================================

app = FastAPI(
    title="Vietnamese Handwriting OCR",
    description="API nhận diện và hiệu chỉnh chữ viết tay tiếng Việt",
    version="1.0.0"
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_PDF_PAGES = 20

recognizer = None

# Khởi tạo đối tượng ViT5, giữ nguyên cơ chế hiện tại
corrector = ControlledCorrector()


# =====================================================
# 2. KHỞI TẠO TROCR
# =====================================================

def get_recognizer():
    global recognizer

    if recognizer is None:
        print("Dang khoi tao TrOCR fine-tuned...")

        selection_path = HANDOFF_DIR / "checkpoints" / "selected_final.json"

        if not selection_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay file checkpoint selection: {selection_path}"
            )

        quantize_env = os.getenv("TROCR_QUANTIZE_INT8", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )

        recognizer = LineRecognizer.from_selection(
            selection_path,
            root=HANDOFF_DIR,
            # Checkpoint selected_final dùng beam 4 theo mặc định; API dùng
            # greedy decoding để giảm thời gian suy luận, nhất là trên CPU.
            num_beams=1,
            batch_size=8,
            quantize_int8=quantize_env
        )

        print(
            f"TrOCR ready | device={recognizer.device} | "
            f"beams={recognizer.num_beams} | batch={recognizer.batch_size}",
            flush=True
        )
        print("Da khoi tao TrOCR fine-tuned!")

    return recognizer

# =====================================================
# 3. MODEL REQUEST HIỆU CHỈNH
# =====================================================

class CorrectionRequest(BaseModel):
    faithful_text: str = Field(
        ...,
        min_length=1,
        description="Văn bản OCR ban đầu"
    )

    protected_numbers: list[str] = Field(default_factory=list)
    protected_names: list[str] = Field(default_factory=list)
    protected_abbreviations: list[str] = Field(default_factory=list)

class ExportDocxRequest(BaseModel):
    paragraphs: list[list[dict]] = Field(
        ...,
        description="Danh sách các đoạn văn bản OCR đã tái cấu trúc"
    )

    title: str | None = Field(
        default="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT",
        description="Tiêu đề tài liệu Word"
    )
class ExportTxtRequest(BaseModel):
    paragraphs: list[list[dict]] = Field(
        ...,
        description="Danh sách các đoạn văn bản OCR đã tái cấu trúc"
    )

    title: str | None = Field(
        default="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT",
        description="Tiêu đề file văn bản"
    )
class ExportPdfRequest(BaseModel):
    paragraphs: list[list[dict]] = Field(
        ...,
        description="Danh sách các đoạn văn bản OCR đã tái cấu trúc"
    )

    title: str | None = Field(
        default="KẾT QUẢ NHẬN DẠNG CHỮ VIẾT",
        description="Tiêu đề file PDF"
    )
# =====================================================
# 4. HEALTH CHECK
# =====================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "ocr_ready": (
            HANDOFF_DIR / "checkpoints" / "selected_final.json"
        ).exists(),
        "ocr_loaded": recognizer is not None,
        "ocr_quantized_int8": bool(getattr(recognizer, "quantized_int8", False)) if recognizer is not None else False,
        "detection_module": "modules.detection",
        "grouping_module": "modules.grouping",
        "correction_ready": True,
        "correction_loaded": corrector.model is not None
    }

# =====================================================
# 5. KIỂM TRA VÀ NHẬN DIỆN ẢNH
# =====================================================

def recognize_image(
    image_path,
    ocr,
    auto_orient: bool = False,
    num_beams: int | None = None,
    max_new_tokens: int | None = None
):
    result = run_pipeline(
        str(image_path),
        ocr,
        auto_orient=auto_orient,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens
    )

    return {
        "faithful_text": result.faithful_text,
        "line_texts": result.line_texts or [],
        "paragraphs": result.paragraphs or [],
        "applied_rotation": int(result.applied_rotation or 0),
        "ocr_seconds": result.ocr_seconds,
        "line_boxes": result.line_boxes or []
    }
# =====================================================
# 6. API NHẬN DIỆN ẢNH / PDF
# =====================================================

@app.post("/recognize")
async def recognize(
    file: UploadFile = File(...),
    auto_orient: bool = Form(False),
    fast_mode: bool = Form(True)
):

    filename = file.filename or "uploaded_file"
    extension = Path(filename).suffix.lower()

    if extension not in [".png", ".jpg", ".jpeg", ".pdf"]:
        raise HTTPException(
            status_code=400,
            detail="Chi ho tro file PNG, JPG, JPEG va PDF"
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="File rong, vui long chon file khac"
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Dung luong file vuot qua 10 MB"
        )

    try:
        ocr = get_recognizer()
        num_beams = 1 if fast_mode else 4
        max_new_tokens = 96 if fast_mode else 128

        # Tạo thư mục tạm, tự động xóa sau khi xử lý
        with tempfile.TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)
            page_results = []

            # -----------------------------------------
            # TRƯỜNG HỢP 1: FILE PDF
            # -----------------------------------------

            if extension == ".pdf":

                try:
                    pdf = fitz.open(stream=file_bytes, filetype="pdf")
                except Exception:
                    raise HTTPException(
                        status_code=400,
                        detail="File PDF khong hop le"
                    )

                if pdf.page_count == 0:
                    pdf.close()
                    raise HTTPException(
                        status_code=400,
                        detail="PDF khong co trang nao"
                    )

                if pdf.page_count > MAX_PDF_PAGES:
                    pdf.close()
                    raise HTTPException(
                        status_code=400,
                        detail="PDF vuot qua gioi han 20 trang"
                    )

                try:
                    for page_index in range(pdf.page_count):

                        page = pdf.load_page(page_index)

                        # Chuyển trang PDF thành ảnh
                        pix = page.get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            alpha=False
                        )

                        image_path = temp_path / (
                            "page_" + str(page_index + 1) + ".png"
                        )

                        pix.save(str(image_path))

                        result = recognize_image(
                            image_path,
                            ocr,
                            auto_orient=auto_orient,
                            num_beams=num_beams,
                            max_new_tokens=max_new_tokens
                        )

                        page_results.append({
                            "page_number": page_index + 1,
                            "faithful_text": result["faithful_text"],
                            "line_texts": result["line_texts"],
                            "paragraphs": result["paragraphs"],
                            "applied_rotation": result["applied_rotation"],
                            "ocr_seconds": result["ocr_seconds"],
                            "line_boxes": result["line_boxes"]
                        })

                finally:
                    pdf.close()

            # -----------------------------------------
            # TRƯỜNG HỢP 2: FILE ẢNH
            # -----------------------------------------

            else:

                try:
                    image = Image.open(BytesIO(file_bytes))
                    image.verify()

                    image = ImageOps.exif_transpose(
                        Image.open(BytesIO(file_bytes))
                    ).convert("RGB")

                except (UnidentifiedImageError, OSError):
                    raise HTTPException(
                        status_code=400,
                        detail="File anh khong hop le"
                    )

                image_path = temp_path / "uploaded_image.png"
                image.save(image_path)

                result = recognize_image(
                    image_path,
                    ocr,
                    auto_orient=auto_orient,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens
                )

                page_results.append({
                    "page_number": 1,
                    "faithful_text": result["faithful_text"],
                    "line_texts": result["line_texts"],
                    "paragraphs": result["paragraphs"],
                    "applied_rotation": result["applied_rotation"],
                    "ocr_seconds": result["ocr_seconds"],
                    "line_boxes": result["line_boxes"]
                })

            # -----------------------------------------
            # GHÉP KẾT QUẢ
            # -----------------------------------------

            faithful_text = "\n\n".join(
                page["faithful_text"]
                for page in page_results
            )
            paragraphs = [
                paragraph
                for page in page_results
                for paragraph in page["paragraphs"]
            ]
            total_ocr_seconds = round(
                sum(float(page["ocr_seconds"] or 0.0) for page in page_results),
                3
            )
            return {
                "status": "success",
                "file_name": filename,
                "page_count": len(page_results),
                "faithful_text": faithful_text,
                "pages": page_results,
                "paragraphs": paragraphs,
                "applied_rotation": (
                    page_results[0]["applied_rotation"]
                    if len(page_results) == 1
                    else 0
                ),
                "ocr_mode": "fast" if fast_mode else "accurate",
                "num_beams": num_beams,
                "ocr_seconds": total_ocr_seconds,
                "corrected_text": None,
                "correction_ready": False
            }

    except HTTPException:
        raise

    except Exception as error:
        print("OCR ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Loi trong qua trinh nhan dien OCR: " + str(error)
        )
# =====================================================
# 7. API HIỆU CHỈNH VĂN BẢN BẰNG ViT5
# =====================================================

@app.post("/correct")
def correct_text(request: CorrectionRequest):

    try:
        # Gọi mô hình ViT5 để hiệu chỉnh văn bản OCR
        result = corrector.propose_edits(
            faithful_text=request.faithful_text,
            protected_numbers=request.protected_numbers,
            protected_names=request.protected_names,
            protected_abbreviations=request.protected_abbreviations
        )

        return {
            "status": "success",
            "faithful_text": result["faithful_text"],
            "protected_text": result["protected_text"],
            "corrected_protected_text": result["corrected_protected_text"],
            "corrected_text": result["corrected_text"],
            "changes": result["changes"],
            "similarity": result["similarity"],
            "similarity_threshold": result["similarity_threshold"],
            "protected_terms": result["protected_terms"],
            "correction_ready": result["correction_ready"],
            "correction_applied": result["correction_applied"],
            "validation_errors": result["validation_errors"],
            "message": result["message"]
        }

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print("ViT5 ERROR:", str(error))

        raise HTTPException(
            status_code=503,
            detail="Khong the thuc hien hieu chinh bang ViT5: " + str(error)
        )
    
# =====================================================
# 8. API XUẤT KẾT QUẢ OCR SANG FILE DOCX
# =====================================================

@app.post("/export/docx")
def export_docx(request: ExportDocxRequest):

    if not request.paragraphs:
        raise HTTPException(
            status_code=400,
            detail="Khong co du lieu van ban de xuat DOCX"
        )

    output_path = None

    try:
        # Tạo file DOCX tạm thời
        with tempfile.NamedTemporaryFile(
            suffix=".docx",
            delete=False
        ) as temp_file:
            output_path = Path(temp_file.name)

        # Gọi module xuất tài liệu của TV2
        xuat_docx(
            cac_doan=request.paragraphs,
            duong_dan=output_path,
            tieu_de=request.title
        )

        # Trả file DOCX về cho người dùng
        return FileResponse(
            path=str(output_path),
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
            filename="ket_qua_ocr.docx",
            background=BackgroundTask(
                os.remove,
                str(output_path)
            )
        )

    except Exception as error:

        if output_path is not None and output_path.exists():
            output_path.unlink()

        print("DOCX EXPORT ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Khong the xuat file DOCX: " + str(error)
        )

# =====================================================
# 9. API XUẤT KẾT QUẢ OCR SANG FILE TXT
# =====================================================

@app.post("/export/txt")
def export_txt(request: ExportTxtRequest):

    if not request.paragraphs:
        raise HTTPException(
            status_code=400,
            detail="Khong co du lieu van ban de xuat TXT"
        )

    output_path = None

    try:
        # Tạo file TXT tạm thời
        with tempfile.NamedTemporaryFile(
            suffix=".txt",
            delete=False
        ) as temp_file:
            output_path = Path(temp_file.name)

        # Gọi module xuất văn bản của TV2
        xuat_txt(
            cac_doan=request.paragraphs,
            duong_dan=output_path,
            tieu_de=request.title
        )

        # Trả file TXT về cho người dùng
        return FileResponse(
            path=str(output_path),
            media_type="text/plain; charset=utf-8",
            filename="ket_qua_ocr.txt",
            background=BackgroundTask(
                os.remove,
                str(output_path)
            )
        )

    except Exception as error:

        if output_path is not None and output_path.exists():
            output_path.unlink()

        print("TXT EXPORT ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Khong the xuat file TXT: " + str(error)
        )

# =====================================================
# 10. API XUẤT KẾT QUẢ OCR SANG FILE PDF
# =====================================================

@app.post("/export/pdf")
def export_pdf(request: ExportPdfRequest):

    if not request.paragraphs:
        raise HTTPException(
            status_code=400,
            detail="Khong co du lieu van ban de xuat PDF"
        )

    output_path = None

    try:
        # Tạo file PDF tạm thời
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as temp_file:
            output_path = Path(temp_file.name)

        # Gọi module xuất tài liệu PDF
        xuat_pdf(
            cac_doan=request.paragraphs,
            duong_dan=output_path,
            tieu_de=request.title
        )

        # Trả file PDF về cho người dùng
        return FileResponse(
            path=str(output_path),
            media_type="application/pdf",
            filename="ket_qua_ocr.pdf",
            background=BackgroundTask(
                os.remove,
                str(output_path)
            )
        )

    except Exception as error:

        if output_path is not None and output_path.exists():
            output_path.unlink()

        print("PDF EXPORT ERROR:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Khong the xuat file PDF: " + str(error)
        )
