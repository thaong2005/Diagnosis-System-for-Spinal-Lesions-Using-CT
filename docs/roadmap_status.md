# Trạng thái lộ trình và tiêu chí hoàn thành

Tài liệu tách từ `AGENTS.md`. Đọc tài liệu này khi đối chiếu số liệu mốc lịch sử, kiểm tra trạng thái từng giai đoạn hoặc lập kế hoạch nghiệm thu Giai đoạn 5. Tài liệu này thay thế vai trò theo dõi trạng thái cho `docs/archive/aospine_implementation_roadmap.md` và `docs/reports/aospine_optimization_roadmap.md` (đã cũ).

## 1. Tổng hợp các giai đoạn

| Giai đoạn | Trạng thái | Mốc Git chính | Tiêu chí hoàn thành / Kết quả đã xác minh |
|---|---|---|---|
| **GĐ0: Kiến trúc thuần Web** | Hoàn thành | PR #16 (`bd81939`) | Loại bỏ Desktop GUI PySide6, giữ duy nhất Web Hybrid Demo (`web/`) + lõi `spinal_ct/` + CLI `tools/` |
| **GĐ1: Chuẩn hóa đo lường & Vá cây quyết định** | Hoàn thành | `56f2a3f` | Vá `non_a1_intervention`, thêm QWK 7 lớp và `Joint Top-1 + 6-Class`, sửa Probability Splitting Bias trong `spinal_ct/aospine_rules.py` |
| **GĐ2: Real OOF Ablation & Vá Burst/B2** | Hoàn thành | `ea29c2f`, `35f7808` | Tách Synthetic Stress-Test (`scripts/run_ablation_study.py`) với Real 5-Fold OOF Ablation (`scripts/run_real_oof_ablation.py`, `N = 52`); vá lỗi `Burst/B2` |
| **GĐ3: Nhánh Ordinal EMD² + Ensemble + Web Auto-Refine** | Hoàn thành | PR #17 (`f042824`: `2aa3e26`, `eb02a90`) | `DualStreamAOSpineNet` `156.939` tham số (`Best Fold = 1`, `Val Loss = 0.6229`), `EnsembleCPUInferenceEngine` (`+31.7 ms/ca`), tự nâng cấp mask `1.5 mm` trên Web Backend |
| **GĐ4: Option 4B + Calibration + Web Folder Upload** | Hoàn thành | PR #18 (`8b928ff`), PR #19 (`03d2daa`), PR #20 (`16cb246`, HEAD `c705c4a`) | Bật mặc định Bi-GRU `loc_only` (`Fixed-80`), sàn trượt tỷ lệ `0.65..0.90`, Temperature Scaling `T_prod = 1.4788`, UI tối giản + upload thư mục + tùy chọn ẩn danh |
| **GĐ5: Mở rộng dữ liệu có giám sát (`A0`/`A2`), ngoại viện & Hoàn thiện khóa luận** | Đang triển khai (đã xong dọn dẹp & tài liệu) | Nhãn loại 43 ca mới đã chốt theo thư mục cha `data/raw/{A0,A1,A2,C}/`; chờ xác nhận vị trí `Đốt gãy` (`0/43`) và nguồn dữ liệu kiểm định ngoại viện |

## 2. Tiến triển chỉ số 5-Fold OOF (`N = 52`, `singleton_isolated = True`)

Tất cả mốc dưới đây giữ nguyên cỡ mẫu `N = 52` ca gãy khớp CSV (`A1: 1, A3: 13, A4: 18, B2: 14, B3: 1, C: 5`; 2 ca `n = 1` cô lập trong `rare_class_challenge_set`). Các mốc lịch sử cũ hơn như Pha 5.1c (`N = 40`) và Pha 5.2+ (`N = 44`) không được quy đổi sang `N = 52`.

| Chỉ số OOF (`N = 52`) | GĐ1 (`56f2a3f`) | GĐ2B (`35f7808`) | GĐ3A.2/3B (`2aa3e26`) | GĐ4B `Fixed-80` (`8b928ff`) | Hiện hành (`c705c4a`, H1+H2) |
|---|---:|---:|---:|---:|---:|
| Phát hiện ca gãy (`!= Normal`) | `98.1%` | `98.1%` | `98.1%` | `98.1%` | **`98.1%` (`51/52`)** |
| Định vị `Top-1` / `Top-2` | `82.7% / 84.6%` | `82.7% / 84.6%` | `82.7% / 86.5%` | `86.5% / 88.5%` | **`86.5% / 88.5%`** |
| `Joint Top-1 + 6-Class` | `30.8%` | `38.5%` | `40.4%` | `42.3%` | **`42.3%` (`22/52`)** |
| `6-Class Acc` / `Balanced Acc` | `34.6% / 41.1%` | `42.3% / 45.2%` | `44.2% / 46.4%` | `46.2% / 47.7%` | **`46.2% / 47.7%`** |
| `Macro-F1` (6 lớp) | `0.2772` | `0.3206` | `0.3405` | `0.3668` | **`0.3668`** |
| `QWK` (6 lớp) | `0.3877` | `0.3846` | `0.3840` | `0.4413` | **`0.4413`** |
| `Group Acc` (`A/B/C`) | `63.5%` | `63.5%` | `65.4%` | `67.3%` | **`67.3%`** |
| Triage mất vững `Sens / Spec / F1` | `68.4% / 57.1% / 0.7429` | `76.3% / 57.1% / 0.7945` | `79.0% / 50.0% / 0.8000` | `78.9% / 50.0% / 0.8000` | **`79.0% / 50.0% / 0.8000`** |
| `ECE` (10-bin) / `NLL` / `Brier` | chưa đo | chưa đo | chưa đo | `0.1669 / 4.0826 / 0.8328` | **`0.1015 / 4.0311 / 0.8092`** |

## 3. Kết quả đánh giá Production gần nhất (2026-12-27)

Cấu hình: `ensemble_5fold` + `sequence_context=ensemble_5fold` (`loc_only`, `Fixed-80`) + `calibration_enabled=True` (`T_prod = 1.4788`). Nguồn: `docs/reports/2026-12-27-batch-diagnosis-8folders-report.md` và `docs/reports/2026-12-27-confidence-calibration-evaluation.md`.

- Chạy lô 8 thư mục (`N = 97`, không gồm `No fracture`): `97/97` hoàn tất (`0` lỗi), thời gian suy luận trung bình `8.89 s/ca` (`sequence_context = 18.59 ms/ca`).
- Phát hiện tổn thương (`!= Normal`): `87/97` (`89.7%`) trên toàn bộ 8 thư mục; `72/77` (`93.5%`) trên 6 lớp trong miền huấn luyện; `51/52` (`98.1%`) trên tập đối chứng CSV.
- Tập đối chứng CSV trên Production (`N = 52`): `Top-1 = 46/52 (88.5%)`, `Top-2 = 46/52 (88.5%)`, `6-Class Acc = 46.2%`, `Joint Top-1 + 6-Class = 23/52 (44.2%)`, `QWK = 0.4628`, `Group Acc = 71.2%`.
- Ca đối chứng không gãy (`No fracture`, `n = 1`): `Specificity = 100.0%` (`Normal`).
- Hai lớp `A0` (`n = 16`) và `A2` (`n = 4`) chưa nằm trong tập nhãn huấn luyện 6 lớp (`A1, A3, A4, B2, B3, C`), nên hệ thống chưa thể dự đoán nhãn `A0` hoặc `A2`.

## 4. Chi tiết Giai đoạn 5 và tiêu chí nghiệm thu

### 4.1. Đã xong
- Chặng 3A (`2026-12-25`): phân đoạn 6 ca `A1` mới (tổng `98` thư mục bệnh nhân trong `data/raw/`), xuất báo cáo từng ca (`patient_report.html` và `.md`) và bảng điền nhãn bác sĩ `data/raw/new_cases_labeling_sheet.csv` gồm `43` dòng (`A0: 16`, `A1: 18`, `A2: 4`, `C: 5`). Cả `43` ca đã có nhãn loại tổn thương AO Spine đúng theo thư mục cha (`phân loại` đã điền `43/43`); hiện chỉ thiếu xác nhận vị trí **`Đốt gãy` (`0/43`)** cụ thể cho từng ca.
- Chặng 3B bán giám sát (`2026-12-27`, đã xóa `.tmp/stage5_semi_supervised/` ngày `2026-12-29`): **NO-GO**. Thử thêm 16 ca `A1+C` (`sample_weight = 0.7`) dùng đốt `Top-1` AI dự đoán làm nhãn giả làm `OOF 6-Class Acc` giảm `46.2% -> 38.5%`, `Joint Top-1 + 6-Class` giảm `42.3% -> 34.6%`, `Macro-F1` giảm `0.3668 -> 0.3151`. Giữ nguyên trọng số `models/`.
- Dọn dẹp & đồng bộ tài liệu (`2026-12-29`): đã xóa các tệp rác cục bộ (`apps/`, `__pycache__/`, `.tmp/stage5_semi_supervised/`, `models/*_fold*.onnx`, `stash@{0}`, 2 script cũ), lưu trữ `docs/archive/aospine_implementation_roadmap.md`, cập nhật `README.md`, `docs/architecture.md`, `docs/guides/body_morphometry.md`, `docs/guides/web_user_guide.md`, chuyển `docs/guides/writing_style.md`.

### 4.2. Cần làm và tiêu chí Go / No-Go
1. **Huấn luyện có giám sát chuẩn (Cách A):**
   - Điều kiện đầu vào: hoàn tất xác nhận vị trí `Đốt gãy` (`0/43`) và `Trạng thái duyệt` trong `data/raw/new_cases_labeling_sheet.csv` (nhãn loại `phân loại` đã xác nhận theo thư mục cha `data/raw/{A0,A1,A2,C}/`).
   - Tiêu chí GO trên 5-Fold OOF mới (`Zero Patient Leakage`, `singleton_isolated = True`): `Top-1 >= 86.5%`, `6-Class Acc > 46.2%`, `Joint Top-1 + 6-Class >= 42.3%`, `Macro-F1 > 0.3668`, `No fracture Spec = 100.0%`.
2. **Mở rộng miền nhãn `A0` và `A2` (yêu cầu phạm vi khóa luận):** bổ sung cơ chế biểu diễn/phân loại `A0` (`16` ca) và `A2` (`4` ca) dựa trên dữ liệu đã xác nhận đốt gãy; kiểm chứng riêng đảm bảo không làm hồi quy hiệu năng 6 lớp hiện hành và giữ `No fracture Spec = 100.0%`.
3. **Kiểm định ngoại viện (External Validation, yêu cầu phạm vi khóa luận):** chuẩn bị dữ liệu CT bệnh viện ngoài (ẩn danh, chưa tham gia huấn luyện), chạy đánh giá đầu–cuối độc lập và báo cáo đầy đủ theo cỡ mẫu riêng biệt. Đạt `0` lỗi `unittest` và `npm --prefix web/frontend run build`.
