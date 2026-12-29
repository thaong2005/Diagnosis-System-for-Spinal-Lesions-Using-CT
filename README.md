# Diagnosis System for Spinal Lesions Using CT

Hệ thống hỗ trợ chẩn đoán tổn thương cột sống từ ảnh chụp CT (DICOM `.zip` / thư mục, `.nii`, `.nii.gz`, `.npy`): dựng thể tích 3D trong hệ tọa độ LPS, tự động định vị 25 đốt sống `C1–S1`, đo hình thái thân đốt chuẩn hóa `256×256` kèm Monte Carlo diện tích (phát hiện Điểm Cùi chỏ), và phân loại chấn thương theo chuẩn **AO Spine** (trọng tâm `T10–L5`, 6 lớp `A1, A3, A4, B2, B3, C` cùng `Normal`) bằng kiến trúc **Hợp nhất 3 Trụ cột AI** kèm tinh chỉnh chuỗi `Option 4B` và hiệu chỉnh xác suất.

Hệ thống vận hành qua giao diện **Web Hybrid Demo** (FastAPI + React 19/Vite/Tailwind) thuần CPU ngoại tuyến. Kết quả suy luận mang tính hỗ trợ nghiên cứu và cần được bác sĩ kiểm tra, xác nhận.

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
3. Tải lên **thư mục DICOM** (chọn thư mục hoặc kéo-thả đệ quy), tệp `.zip` DICOM, `.nii` hoặc `.nii.gz` (chọn Series CT nếu có nhiều chuỗi), bật/tắt tùy chọn **ẩn danh bệnh nhân** (mặc định bật), hoặc chọn từ danh sách **10 nhóm ca mẫu AO Spine** cấu hình trong `web/backend/demo_samples.local.json`.
4. Xem ảnh **3D MPR** tương tác (Axial/Sagittal/Coronal), kiểm tra bảng phân loại **AO Spine (`C1–S1`, trọng tâm `T10–L5`)** với điểm định vị (`Loc`) và mức nặng (`Sev`), mở trình **Đo & Chỉnh thân đốt** (`BodyReviewEditor`) để tinh chỉnh mask/6 mốc `AS..PI`, xem biểu đồ hội tụ Monte Carlo diện tích / LoG, xác nhận kết quả và tải báo cáo HTML độc lập.

[Hướng dẫn sử dụng Web](docs/guides/web_user_guide.md) ·
[Đo thân đốt và MC diện tích](docs/guides/body_morphometry.md) ·
[Đặc tả kiến trúc AO Spine](docs/aospine_architecture_and_specification.md) ·
[Quy tắc nghiệp vụ & công thức](docs/business_rules_and_formulas.md) ·
[Trạng thái lộ trình](docs/roadmap_status.md).

## Phạm vi & Chức năng Hiện hành

| Chức năng | Trạng thái |
|---|---|
| Đọc DICOM, NIfTI, NPY & chọn Series | Kiểm tra HU/geometry LPS, phát hiện nhiều series, ghép mảng `int16` mmap tiết kiệm RAM |
| Định vị đốt sống (`C1–S1`) | TotalSegmentator `2.18.0` (`3 mm` nhanh hoặc `1.5 mm` chi tiết), tự động nâng cấp mask `1.5 mm` khi phát hiện vỡ (`detect_broken_spine_mask`), MC nhiễu HU qua CLI |
| Vùng thân đốt 2D & 6 mốc (`AS..PI`) | Tách thân đốt/cung sau và đặt 6 mốc tự động hoặc chỉnh thủ công trên mặt phẳng LPS 3D |
| Blob analysis & chuẩn hóa `256×256` | Moment ellipse, diện tích/tỷ lệ/solidity, chiều cao `Ha/Hm/Hp`, độ lồi tường sau `Δ_post` |
| Monte Carlo diện tích (Elbow) | Lấy mẫu điểm đều `100–10,000,000`, Wilson 95% CI, tự động xác định Điểm Cùi chỏ |
| Phân loại AO Spine 3 Trụ cột (`T10–L5`) | Luật mờ hình thái + `AOSpinePrototypeBank` + `5-Fold Ensemble` `DualStreamAOSpineNet` (`.pt`, nhánh `AsymmetricEMDSquaredLoss`) + 9 Biomechanical Guards (gồm sàn trượt tỷ lệ) |
| Tinh chỉnh chuỗi & Calibration | Option 4B Bi-GRU `loc_only` lịch `Fixed-80` (bật mặc định, chỉ chỉnh `Loc`) + `Temperature Scaling` (`T_prod = 1.4788`, cấu hình `models/confidence_calibration.json`) |
| Web Hybrid Demo (`web/`) | FastAPI + SQLite `JobStore` + React 19/Vite/Tailwind + Upload chunk/thư mục + Ẩn danh bệnh nhân + 10 nhóm ca mẫu + 3D MPR + `BodyReviewEditor` + Xuất HTML |

## Kết quả Nghiệm thu Mô hình (`main` `c705c4a`)

Cấu hình hiện hành: GĐ3A.2 `DualStreamAOSpineNet` (`156.939` tham số, `Best Fold = 1`, `Val Loss = 0.6229`, huấn luyện 5-fold tách bệnh nhân trên `52` ca khớp CSV, `381` mẫu ROI sạch; `2` ca lớp hiếm `n = 1` cô lập trong `rare_class_challenge_set`) + Production Prototype Bank (`609` mẫu Normal gồm `548` đốt lành ngoại viện + `57` mẫu tổn thương) + Option 4B `loc_only` `Fixed-80` + Hướng 1 sàn trượt tỷ lệ + Hướng 2 `Temperature Scaling` (`T_prod = 1.4788`).

| Chỉ số đánh giá | 5-Fold OOF (`N = 52`) | Prod CSV (`N = 52`) | Prod 8 thư mục (`N = 97`) |
|---|---:|---:|---:|
| Phát hiện ca gãy (`!= Normal`) | 51/52 (98.1%) | 51/52 (98.1%) | 87/97 (89.7%) *(72/77 = 93.5% trong miền 6 lớp)* |
| Định vị Top-1 / Top-2 | 86.5% / 88.5% | 88.5% / 88.5% | Không có nhãn vị trí đầy đủ |
| Joint Top-1 + 6-Class | 42.3% (22/52) | 44.2% (23/52) | Không có nhãn vị trí đầy đủ |
| 6-Class Accuracy (`A1–C`) | 46.2% | 46.2% | 35.1% *(trong miền 6 lớp, `N = 77`)* |
| Balanced Accuracy / Macro-F1 | 47.7% / 0.3668 | — | 28.8% / 0.2983 *(trong miền 6 lớp, `N = 77`)* |
| Quadratic Weighted Kappa (`QWK`) | 0.4413 | 0.4628 | 0.3401 *(trong miền 6 lớp, `N = 77`)* |
| Group Accuracy (`A/B/C`) | 67.3% | 71.2% | 64.9% *(trong miền 6 lớp, `N = 77`)* |
| Triage `C/B3/B2/A4` (Sens / Spec / F1) | 79.0% / 50.0% / 0.8000 | 76.3% / 50.0% / 0.7838 | 79.1% / 58.8% / 0.7473 *(trong miền 6 lớp, `N = 77`)* |
| Calibration `ECE` / `NLL` / `Brier` | 0.1015 / 4.0311 / 0.8092 | — | — |

Ca đối chứng `No fracture` (`n = 1`) giữ kết quả `Normal`, `Specificity = 100.0%` (`0` dương tính giả). Hai lớp `A0` (`n = 16`) và `A2` (`n = 4`) chưa nằm trong miền huấn luyện 6 lớp hiện hành và thuộc kế hoạch mở rộng tiếp theo của khóa luận (xem [Trạng thái lộ trình](docs/roadmap_status.md)).

## Cấu trúc Dự án

```text
spinal_ct/            Thư viện lõi: CT I/O, định vị, hình thái, MC, 3 Trụ cột AO Spine, Option 4B
web/                  Web Hybrid Demo (backend FastAPI + frontend React/Vite/Tailwind)
scripts/              Pipeline batch 3 Trụ cột, huấn luyện CNN/Option 4B, ablation thực tế, calibration
models/               Trọng số DualStreamAOSpineNet (.pt/.onnx), Prototype Bank, confidence_calibration.json
tools/                CLI chuẩn bị dữ liệu, chạy TotalSegmentator và đánh giá hình thái
tests/                Bộ kiểm thử tự động (23 tệp unittest, 295 test cases)
docs/                 Đặc tả, quy tắc nghiệp vụ, trạng thái lộ trình, hướng dẫn (guides/) và lưu trữ (archive/)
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
npm --prefix web/frontend run build
```

[Định vị đốt sống](docs/guides/vertebral_localization.md) ·
[MC nhiễu HU](docs/guides/monte_carlo.md) ·
[Công cụ phát triển](docs/guides/development_tools.md).
