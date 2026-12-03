# Tổ chức & Kiến trúc Dự án

Cập nhật: 03/12/2026.

## Tổng quan Các Thành phần Đang dùng

Dự án tổ chức theo mô hình module Python dùng chung (`spinal_ct/`) kết hợp lớp ứng dụng Web (`web/`), Desktop (`apps/`), pipeline huấn luyện/đánh giá (`scripts/`) và công cụ CLI (`tools/`), gọi từ gốc repository bằng `python -m` hoặc bộ launcher `.bat`.

| Thành phần | Trách nhiệm chính |
|---|---|
| `spinal_ct/ct_io.py`, `localization.py`, `review.py`, `overlays.py` | Nạp DICOM/NIfTI/NPY, kiểm tra hình học LPS, ánh xạ 25 đốt `C1–S1`, resample lưới hiển thị và vẽ contour/preview |
| `spinal_ct/body_region.py`, `blob_analysis.py`, `area_monte_carlo.py`, `morphometry.py`, `morphometry_render.py` | Mặt phẳng cắt `BodyPlane`, tách thân đốt/cung sau, 6 mốc chiều cao, chuẩn hóa `256×256`, MC diện tích (Elbow), chỉ số liên đốt `T10–L5` và render PACS |
| `spinal_ct/aospine_rules.py`, `prototype_bank.py`, `aospine_dataset.py`, `aospine_model.py`, `aospine_fusion.py` | Kiến trúc 3 Trụ cột AO Spine: Luật mờ cơ sinh học (Pillar 1), Ngân hàng mẫu 2 bước (Pillar 2), CNN Dual-Stream 2.5D (Pillar 3) và Hợp nhất thích nghi + Biomechanical Guards |
| `spinal_ct/blob_detection.py`, `monte_carlo.py`, `result_catalog.py` | LoG gợi ý tâm thân đốt; MC nhiễu HU qua CLI; quét thư mục kết quả cho Desktop app |
| `web/backend/` (`main.py`, `pipeline.py`, `body_editor.py`, `job_store.py`, `config.py`) | Máy chủ FastAPI phục vụ 21 API routes + SPA tĩnh `web/frontend/dist`, hàng đợi SQLite `JobStore`, trích xuất Zip Slip an toàn, slice MPR nhị phân gzip (`int16`) và API đo thân đốt tương tác |
| `web/frontend/src/` (`App.tsx`, `client.ts`, `clinicalFormat.ts`, 6 components) | Giao diện React 19 + TypeScript + Vite 6 + Tailwind v4: upload chunk ẩn danh, Modal chọn Series, 3D MPR (`S/I/A/P/R/L` + side callouts), chẩn đoán 3 Trụ cột và trình chỉnh sửa `BodyReviewEditor` / `BodyAdvancedTab` |
| `scripts/` (`run_batch_diagnosis.py`, `export_patient_and_comparison_reports.py`, `train_aospine_25d.py`, `run_ablation_study.py`, `prepare_*`, ...) | Pipeline batch 54 ca, xuất báo cáo HTML/MD từng bệnh nhân, chuẩn bị Dual-ROI 5-fold, huấn luyện CNN 2.5D và nghiên cứu ablation |
| `models/` | Trọng số đã huấn luyện `aospine_dualstream_best.pt` / `.onnx`, `aospine_prototype_bank.json`, `training_5fold_summary.json` |
| `apps/` (`demo.py`, `body_review.py`, `tasks.py`, `ui_fonts.py`) | Ứng dụng Desktop PySide6 chạy song song ngoại tuyến (`start_demo.bat`), dùng `QThread` worker (`apps/tasks.py`) |
| `tools/` (`localize_vertebrae.py`, `analyze_vertebral_body.py`, `evaluate_*`, ...) | CLI adapter gọi TotalSegmentator `2.18.0` trong `.venv-model` và các lệnh đánh giá/kiểm tra dữ liệu |
| `tests/` | 24 tệp kiểm thử tự động (`unittest`), bao phủ lõi `spinal_ct/`, `web/backend/`, `apps/`, `scripts/` và `tools/` |

## Quy ước Dữ liệu, Vận hành & Bảo mật

1. **Zero Label Leakage & Ẩn danh Web:**
   - Adapter `tools/localize_vertebrae.py` và `web/backend/pipeline.py` chỉ truyền thể tích CT đã kiểm tra hình học vào TotalSegmentator; không dùng nhãn CSV làm đầu vào suy luận.
   - Trên Web Hybrid Demo, lịch sử job (`GET /api/jobs`) và danh sách ca mẫu chỉ dùng mã job hoặc nhãn ẩn danh; `web/backend/demo_samples.local.json`, `.env`, `storage/`, `data/` và `sample_config.py` đều bị `.gitignore` chặn tuyệt đối.
2. **Quản lý Trạng thái Đo thân đốt (`BodySession` / `BodyReviewEditor`):**
   - Mặt phẳng cắt lưu trong hệ tọa độ vật lý LPS; lưới hiển thị và ảnh chuẩn hóa `256×256` được sinh độc lập mà không làm biến đổi voxel mask gốc.
   - Thay đổi mask, 6 mốc `AS..PI` hoặc nhóm tuổi hủy trạng thái xác nhận (`approved`) và kích hoạt tính lại các chỉ số AO Spine liên đốt (`SpineSession`).
3. **Lưu trữ & Môi trường Cục bộ (Git ignore):**
   - `data/raw/`, `data/external/`, `data/processed/`, `data/output/<slug>/`: dữ liệu CT, ROI trung gian và kết quả theo bệnh nhân (`dinh_vi_cot_song/`, `do_than_dot/`).
   - `storage/jobs/`: SQLite `jobs.db`, volume `ct_hu.npy` (`int16` `mmap_mode='r'`), `display_labels.npy` (`uint8`) và `body_sessions/`.
   - `.venv/` (App & Web), `.venv-model/` (TotalSegmentator), `.tmp/totalsegmentator/` (trọng số model), `web/frontend/node_modules/` và `web/frontend/dist/`: không đưa vào Git.

## Tài liệu Liên quan

- Bắt đầu và lệnh chạy nhanh: [README.md](../README.md)
- Đặc tả 3 Trụ cột AO Spine: [Đặc tả kiến trúc AO Spine](aospine_architecture_and_specification.md) và [Lộ trình triển khai](aospine_implementation_roadmap.md)
- Hướng dẫn chuyên sâu: `docs/guides/` (`User_guild.md`, `body_morphometry.md`, `vertebral_localization.md`, `monte_carlo.md`, `windows_integration.md`, `development_tools.md`)
- Tài liệu lịch sử đã đóng: [Mục lục archive](archive/README.md)
