# Diagnosis System for Spinal Lesions Using CT

Hệ thống hỗ trợ chẩn đoán tổn thương cột sống từ ảnh chụp CT (DICOM / NIfTI / NPY): dựng thể tích 3D trong hệ tọa độ LPS, tự động định vị 25 đốt sống `C1–S1`, đo hình thái thân đốt sống chuẩn hóa `256×256` kèm Monte Carlo diện tích (phát hiện Điểm Cùi chỏ), và phân loại chấn thương cột sống ngực–thắt lưng **`T10–L5`** theo chuẩn **AO Spine** bằng kiến trúc **Hợp nhất 3 Trụ cột AI**.

Hệ thống vận hành qua giao diện **Web Hybrid Demo** (FastAPI + React/Vite/Tailwind). Kết quả suy luận mang tính hỗ trợ nghiên cứu và cần được bác sĩ kiểm tra, xác nhận.

## Bắt đầu nhanh

1. Cài môi trường Python (`.venv`, `.venv-model`) theo [hướng dẫn Windows](docs/guides/windows_integration.md) và cài thêm gói Web:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r web\backend\requirements-web.txt
   ```
2. Khởi chạy **1-click** (tự build `web/frontend/dist` nếu cần và mở trình duyệt tại `http://127.0.0.1:8000/`):
   ```powershell
   .\start_web_backend.bat
   ```
   *(Chế độ phát triển Hot-Reload Backend `:8000` + Vite `:5173`: chạy `.\start_web_dev.bat`.)*
3. Tải lên tệp `.zip` DICOM / `.nii` / `.nii.gz` (chọn Series CT nếu có nhiều chuỗi) hoặc chọn ca mẫu cấu hình trong `web/backend/demo_samples.local.json`.
4. Xem ảnh **3D MPR** tương tác (Axial/Sagittal/Coronal), kiểm tra bảng phân loại **AO Spine (`C1–S1`, trọng tâm `T10–L5`)** với điểm định vị (`Loc`) và mức nặng (`Sev`), mở trình **Đo & Chỉnh thân đốt** (`BodyReviewEditor`) để tinh chỉnh mask/6 mốc `AS..PI`, xem biểu đồ hội tụ Monte Carlo diện tích / LoG, xác nhận kết quả và tải báo cáo HTML độc lập.

[Hướng dẫn sử dụng Web](docs/guides/web_user_guide.md) ·
[Đo thân đốt và MC diện tích](docs/guides/body_morphometry.md) ·
[Đặc tả kiến trúc AO Spine](docs/aospine_architecture_and_specification.md).

## Phạm vi & Chức năng Hiện hành

| Chức năng | Trạng thái |
|---|---|
| Đọc DICOM, NIfTI, NPY & chọn Series | Kiểm tra HU/geometry LPS, phát hiện nhiều series, ghép mảng `int16` mmap tiết kiệm RAM |
| Định vị đốt sống (`C1–S1`) | TotalSegmentator `2.18.0` (chế độ chi tiết `1.5 mm` hoặc nhanh `3 mm`) + MC nhiễu HU qua CLI |
| Vùng thân đốt 2D & 6 mốc (`AS..PI`) | Tách thân đốt/cung sau và đặt 6 mốc tự động hoặc chỉnh thủ công trên mặt phẳng LPS 3D |
| Blob analysis & chuẩn hóa `256×256` | Moment ellipse, diện tích/tỷ lệ/solidity, chiều cao `Ha/Hm/Hp`, độ lồi tường sau `Δ_post` |
| Monte Carlo diện tích (Elbow) | Lấy mẫu điểm đều `100–10,000,000`, Wilson 95% CI, tự động xác định Điểm Cùi chỏ |
| Phân loại AO Spine 3 Trụ cột (`T10–L5`) | Pillar 1 (Luật mờ hình thái) + Pillar 2 (`AOSpinePrototypeBank`) + Pillar 3 (`DualStreamAOSpineNet`) + Biomechanical Guards |
| Web Hybrid Demo (`web/`) | FastAPI + SQLite `JobStore` + React 19/Vite/Tailwind + 3D MPR + `BodyReviewEditor` + Xuất báo cáo HTML |

## Kết quả Nghiệm thu Mô hình (Pha 5.5c)

Huấn luyện 5-Fold `DualStreamAOSpineNet` (`Best Fold = 0`, `Val Loss = 0.4811`) trên `52` ca khớp CSV (`381` mẫu ROI sạch, `Zero Patient Leakage`; `2` ca lớp hiếm `n=1` cô lập trong `rare_class_challenge_set`) kết hợp Production Prototype Bank (`548` đốt lành ngoại viện):

| Chỉ số đánh giá | Prod 5.5c (`N=52`) | OOF 5.5c (`N=52`) | Prod 5.5c (`N=44`) | OOF 5.5c (`N=44`) |
|---|---:|---:|---:|---:|
| Phát hiện ca gãy (`!= Normal`) | 51/52 (98.1%) | 51/52 (98.1%) | 43/44 (97.7%) | 43/44 (97.7%) |
| Định vị Top-1 / Top-2 | 82.7% / 86.5% | 82.7% / 84.6% | 81.8% / 86.4% | 81.8% / 84.1% |
| 6-Class Accuracy (`A1–C`) | 36.5% | 34.6% | 40.9% | 38.6% |
| Balanced Accuracy / Macro-F1 | 42.3% / 0.2956 | 41.1% / 0.2772 | 45.4% / 0.3399 | 43.8% / 0.3191 |
| Quadratic Weighted Kappa ($\kappa_w$) | 0.4381 | 0.3877 | 0.4902 | 0.4379 |
| Group Accuracy (`A/B/C`) | 69.2% | 63.5% | 72.7% | 68.2% |
| Triage Sens / Spec / F1 | 68.4% / 64.3% / 0.7536 | 68.4% / 57.1% / 0.7429 | 76.7% / 64.3% / 0.7931 | 73.3% / 57.1% / 0.7586 |

Ca đối chứng `No fracture` (`le_thi_hong_tham`) giữ kết quả `Normal`, `0` dương tính giả.

## Cấu trúc Dự án

```text
spinal_ct/            Thư viện lõi: CT I/O, định vị, hình thái, MC, 3 Trụ cột AO Spine
web/                  Web Hybrid Demo (backend FastAPI + frontend React/Vite/Tailwind)
scripts/              Pipeline batch 3 Trụ cột, huấn luyện CNN 2.5D, ablation & xuất báo cáo
models/               Trọng số DualStreamAOSpineNet (.pt/.onnx) & aospine_prototype_bank.json
tools/                CLI chuẩn bị dữ liệu, chạy TotalSegmentator và đánh giá hình thái
tests/                Bộ kiểm thử tự động (unittest)
docs/                 Đặc tả kiến trúc, hướng dẫn (guides/) và tài liệu lưu trữ (archive/)
data/                 Dữ liệu CT và kết quả cục bộ (Git ignore)
storage/              SQLite jobs.db và phiên chạy tạm của Web Backend (Git ignore)
```

Môi trường `.venv` dành cho Web Backend, script và kiểm thử; `.venv-model` dành cho TotalSegmentator `2.18.0`; trọng số TotalSegmentator lưu tại `.tmp/totalsegmentator/`. Quy tắc chi tiết xem tại [Kiến trúc dự án](docs/architecture.md).

## Lệnh thường dùng

Chạy các lệnh từ thư mục gốc PowerShell, không cần kích hoạt môi trường:

```powershell
.\.venv\Scripts\python.exe -m tools.inspect_dicom --input data/raw/case_demo
.\.venv\Scripts\python.exe -m tools.localize_vertebrae --input data/processed/case_demo/ct_hu.npy --output data/processed/case_demo/localization --backend .\.venv-model\Scripts\TotalSegmentator.exe --device cpu --fast
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -u -m unittest discover -s tests
```

Để build Frontend Web:

```powershell
npm --prefix web/frontend run build
```

[Định vị đốt sống](docs/guides/vertebral_localization.md) ·
[MC nhiễu HU](docs/guides/monte_carlo.md) ·
[Công cụ phát triển](docs/guides/development_tools.md).
