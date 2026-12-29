# Tổ chức & Kiến trúc Dự án

Cập nhật: `29/12/2026` (nhánh `main`, commit `c705c4a`).

## Tổng quan Các Thành phần Đang dùng

Dự án tổ chức theo mô hình module Python dùng chung (`spinal_ct/`) kết hợp ứng dụng **Web Hybrid Demo** (`web/`), pipeline huấn luyện/đánh giá (`scripts/`) và công cụ CLI (`tools/`), gọi từ gốc repository bằng `python -m` hoặc bộ launcher `.bat`.

| Thành phần | Trách nhiệm chính |
|---|---|
| `spinal_ct/ct_io.py`, `localization.py`, `review.py`, `overlays.py` | Nạp DICOM/NIfTI/NPY, kiểm tra hình học LPS, ánh xạ 25 đốt `C1–S1`, tập trung ngưỡng theo vùng tại `get_region_biomech_config(level)`, resample lưới hiển thị và vẽ contour/preview |
| `spinal_ct/body_region.py`, `blob_analysis.py`, `area_monte_carlo.py`, `morphometry.py`, `morphometry_render.py` | Mặt phẳng cắt `BodyPlane`, tách thân đốt/cung sau, 6 mốc chiều cao, chuẩn hóa `256×256`, MC diện tích (Elbow), `detect_broken_spine_mask()`, loader singleton AI, chỉ số liên đốt `C1–S1` (trọng tâm `T10–L5`) và render PACS |
| `spinal_ct/aospine_rules.py`, `prototype_bank.py`, `aospine_dataset.py`, `aospine_model.py`, `aospine_fusion.py`, `sequence_context.py` | Kiến trúc 3 Trụ cột AO Spine + Option 4B: Luật mờ cơ sinh học & `apply_temperature_scaling` (Trụ cột 1), Ngân hàng mẫu 2 bước (Trụ cột 2), `DualStreamAOSpineNet` + `AsymmetricEMDSquaredLoss` + `EnsembleCPUInferenceEngine` (Trụ cột 3), Hợp nhất thích nghi + 9 Biomechanical Guards (gồm sàn trượt tỷ lệ) và Bi-GRU chuỗi `loc_only` `Fixed-80` |
| `spinal_ct/blob_detection.py`, `monte_carlo.py`, `annotations.py`, `labels.py` | LoG gợi ý tâm thân đốt; MC nhiễu HU qua CLI; schema annotation 3D và đọc nhãn ẩn danh |
| `web/backend/` (`main.py`, `pipeline.py`, `body_editor.py`, `job_store.py`, `config.py`) | Máy chủ FastAPI phục vụ API + SPA tĩnh `web/frontend/dist`, hàng đợi SQLite `JobStore` (cột `patient_name`), upload chunk và upload thư mục DICOM theo lô (`POST /api/uploads/{upload_id}/files`), chống Zip Slip/Path Traversal, slice MPR nhị phân gzip (`int16`), tự nâng cấp mask `1.5 mm` có fallback, đo thân đốt tương tác |
| `web/frontend/src/` (`App.tsx`, `client.ts`, `clinicalFormat.ts`, 6 components) | Giao diện React 19 + TypeScript + Vite 6 + Tailwind v4: `HeaderBar` (badge trạng thái gộp, nút ẩn danh bệnh nhân), `InputStage` (tải tệp/thư mục, chọn Series, 10 nhóm ca mẫu AO Spine), `Mpr3DViewer`, `DiagnosisView` (`Loc`/`Sev`, xác nhận), `BodyReviewEditor` và `BodyAdvancedTab` |
| `scripts/` (11 tệp `.py`) | `run_batch_diagnosis.py`, `export_patient_and_comparison_reports.py`, `prepare_aospine_dataset.py`, `prepare_external_normals.py`, `build_production_prototype_bank.py`, `train_aospine_25d.py`, `train_sequence_context.py`, `calibrate_confidence.py`, `run_real_oof_ablation.py`, `run_ablation_study.py`, `evaluate_aospine_baseline.py` |
| `models/` | `aospine_dualstream_best.pt` / `.onnx`, `aospine_dualstream_fold{0..4}.pt` (gitignored), `seq_context_fold_{0..4}.pt` (gitignored), `aospine_prototype_bank.json`, `confidence_calibration.json`, `training_5fold_summary.json` (runtime chỉ nạp `.pt`, không nạp `.onnx`) |
| `tools/` (10 tệp `.py`) | CLI adapter gọi TotalSegmentator `2.18.0` trong `.venv-model` và các lệnh kiểm tra DICOM, chuẩn bị CT, đánh giá hình thái |
| `tests/` (23 tệp `.py`) | `295` bài kiểm thử tự động (`unittest`), bao phủ lõi `spinal_ct/`, `web/backend/`, `scripts/` và `tools/` |

## Quy ước Dữ liệu, Vận hành & Bảo mật

1. **Zero Label Leakage & Ẩn danh Web:**
   - Adapter `tools/localize_vertebrae.py` và `web/backend/pipeline.py` chỉ truyền thể tích CT đã kiểm tra hình học vào TotalSegmentator; không dùng nhãn CSV làm đầu vào suy luận.
   - Khi chạy đánh giá `--oof`, cả 3 singleton toàn cục (`_INFERENCE_ENGINE`, `_PROTOTYPE_BANK`, `_SEQUENCE_CONTEXT_ENGINE`) đều phải là `None`.
   - Trên Web Hybrid Demo, mặc định bật ẩn danh bệnh nhân (`sessionStorage`); người dùng có thể bật/tắt tùy chọn hiển thị tên trích từ tệp/thư mục đầu vào. `web/backend/demo_samples.local.json`, `.env`, `storage/` và `data/` đều bị `.gitignore` chặn.
2. **Quản lý Trạng thái Đo thân đốt (`BodySession` / `BodyReviewEditor`):**
   - Mặt phẳng cắt lưu trong hệ tọa độ vật lý LPS; lưới hiển thị và ảnh chuẩn hóa `256×256` được sinh độc lập mà không làm biến đổi voxel mask gốc.
   - Thay đổi mask, 6 mốc `AS..PI` hoặc nhóm tuổi hủy trạng thái xác nhận (`approved`) và kích hoạt tính lại các chỉ số AO Spine liên đốt (`SpineSession`).
3. **Lưu trữ & Môi trường Cục bộ (Git ignore):**
   - `data/raw/`, `data/external/`, `data/processed/`, `data/output/<slug>/`: dữ liệu CT, CSV nhãn, ROI trung gian và kết quả theo bệnh nhân.
   - `storage/jobs/`: SQLite `jobs.db`, volume `ct_hu.npy` (`int16` `mmap_mode='r'`), `display_labels.npy` (`uint8`) và `body_sessions/`.
   - `.venv/` (Web Backend & CLI), `.venv-model/` (TotalSegmentator), `.tmp/totalsegmentator/` (trọng số model), `web/frontend/node_modules/` và `web/frontend/dist/`: không đưa vào Git.

## Tài liệu Liên quan

- Bắt đầu và lệnh chạy nhanh: [README.md](../README.md)
- Đặc tả 3 Trụ cột AO Spine: [Đặc tả kiến trúc AO Spine](aospine_architecture_and_specification.md)
- Ngưỡng, công thức, 9 Guards và ví dụ số: [Quy tắc nghiệp vụ và công thức](business_rules_and_formulas.md)
- Trạng thái lộ trình GĐ0–GĐ5 và tiêu chí Go/No-Go: [Trạng thái lộ trình](roadmap_status.md)
- Hướng dẫn chuyên sâu: `docs/guides/` (`web_user_guide.md`, `body_morphometry.md`, `vertebral_localization.md`, `monte_carlo.md`, `windows_integration.md`, `development_tools.md`, `writing_style.md`)
- Tài liệu lịch sử đã đóng: [Mục lục archive](archive/README.md)
