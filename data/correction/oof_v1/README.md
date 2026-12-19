# Dữ liệu sửa lỗi OCR → văn bản đúng (oof_v1)

Tạo bởi T17 (TV1), ngày 2026-12-07. Dùng cho T23 (TV3): fine-tune ViT5.

## Tệp

| Tệp | Số cặp | Dùng để |
| --- | --- | --- |
| `correction_train.jsonl` / `.csv` | 11,238 | Huấn luyện ViT5 |
| `correction_val.jsonl` / `.csv` | 1,133 | Chọn checkpoint ViT5 (dev) |

Mỗi dòng: `source` (văn bản OCR, có lỗi) → `target` (nhãn đúng). Cột `origin` cho biết nguồn:

- `oof`: lỗi OCR thật, 5,937 cặp. Mô hình TrOCR của fold k chỉ huấn luyện trên người viết của các fold khác, rồi đọc fold k.
- `synthetic`: lỗi tổng hợp, 5,301 cặp. Sinh từ nhãn train theo tần suất thay/xóa/chèn ký tự học được từ cặp `oof`; không thay, xóa hay chèn chữ số.
- `base_v1_val`: 1,133 cặp. Checkpoint `base_v1` (T08) đọc tập validation; người viết validation không có trong train của `base_v1`.

## Mức lỗi

| Nhóm | CER | Cặp giống hệt (source = target) |
| --- | --- | --- |
| oof | 5.74% | 22.0% |
| synthetic | 6.92% | 0% (đã bỏ cặp không có lỗi) |
| base_v1_val | 5.95% | 23.6% |

Nên giữ các cặp giống hệt khi huấn luyện: chúng dạy ViT5 không sửa câu đã đúng (tránh overcorrection).

## Chống rò rỉ dữ liệu

- Đạt: Không có ảnh nào thuộc tập test
- Đạt: Không có người viết nào của tập test
- Đạt: Correction-train chỉ từ ảnh train
- Đạt: Correction-val chỉ từ ảnh validation
- Đạt: Người viết train/val correction không trùng
- Đạt: Mỗi dòng OOF do mô hình CHƯA thấy người viết đó dự đoán
- Đạt: Mô hình fold khởi tạo từ TrOCR gốc (không từ base_v1)
- Đạt: Lỗi tổng hợp chỉ sinh từ nhãn train
- Đạt: Mỗi dòng train có đúng 1 cặp OOF

- Tập test (202 dòng, 6 người viết) không được dùng ở bất kỳ bước nào. Giữ nguyên quy tắc này khi huấn luyện và chọn mô hình ViT5.
- 182/1,133 câu đích của validation trùng nguyên văn một câu trong train (cùng nội dung, khác người viết). Cột `target_in_train` đánh dấu các câu này; nên báo cáo kết quả dev cả có và không có nhóm này.

## Cấu hình

- Số fold: 3, chia theo người viết, cân bằng số dòng.
- Mô hình fold: `microsoft/trocr-base-handwritten`, 8 epoch, cùng siêu tham số với `base_v1`, chọn checkpoint theo CER trên validation.
- Giải mã: greedy, tối đa 128 token, giống lúc chạy pipeline.
- Văn bản: Unicode NFC, bỏ khoảng trắng hai đầu.
