# Hướng dẫn Sử dụng Web Hybrid Demo

Tài liệu này hướng dẫn quy trình vận hành hệ thống chẩn đoán tổn thương cột sống qua giao diện **Web Hybrid Demo** (FastAPI + React/Vite/Tailwind).

## 1. Cài đặt và khởi chạy

1. Cài đặt môi trường Python (`.venv`, `.venv-model`) theo [hướng dẫn cài đặt Windows](windows_integration.md) và cài đặt các gói Web:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r web\backend\requirements-web.txt
   ```
2. Khởi chạy ứng dụng 1-click tại thư mục gốc dự án (tự động build `web/frontend/dist` nếu cần và mở trình duyệt tại `http://127.0.0.1:8000/`):
   ```powershell
   .\start_web_backend.bat
   ```
   *(Chế độ phát triển Hot-Reload Backend `:8000` + Vite `:5173`: chạy `.\start_web_dev.bat`.)*

## 2. Nạp dữ liệu CT đầu vào

Tại màn hình khởi đầu (`InputStage`), người dùng chọn một trong hai cách:

- **Tải lên CT mới:** Chọn tệp `.zip` chứa thư mục DICOM hoặc tệp `.nii` / `.nii.gz`. Hệ thống kiểm tra tính toàn vẹn hình học LPS và tự động hiển thị hộp thoại chọn **Series** nếu thư mục DICOM chứa nhiều chuỗi chụp.
- **Chọn ca mẫu cục bộ:** Chọn từ danh sách cấu hình trong `web/backend/demo_samples.local.json` (tạo từ `demo_samples.example.json`, không đưa vào Git).

Theo dõi tiến trình định vị `C1–S1` qua TotalSegmentator và suy luận 3 Trụ cột AO Spine theo thời gian thực.

## 3. Khảo sát 3D MPR và bảng chẩn đoán AO Spine

Sau khi xử lý xong, giao diện chính (`DiagnosisView`) hiển thị:

- **Khung nhìn 3D MPR (`Mpr3DViewer`):** Ba mặt phẳng trực giao **Axial**, **Sagittal**, **Coronal** kèm thanh trượt lát cắt, điều chỉnh cửa sổ sáng/tối (`WL`/`WW`), bật/tắt lớp phủ mặt nạ đốt sống (`C1–S1`) và chỉ dẫn hướng giải phẫu (`S/I/A/P/R/L`).
- **Bảng xếp hạng đốt sống:** Hiển thị tách bạch **Điểm định vị (`Loc`)** và **Mức nặng (`Sev`)** tại banner tổng quan, danh sách xếp hạng bên trái và khung chi tiết từng đốt.
- **Phân vùng giải phẫu (`C1–S1`):** Nhóm `C1, C2, S1` ở chế độ mốc tham chiếu giải phẫu; nhóm `C3–T9` ở chế độ `regional_2pillar`; nhóm `T10–L5` ở chế độ `full_3pillar` đầy đủ.

## 4. Đo và chỉnh sửa thân đốt (`BodyReviewEditor`)

Chọn một đốt sống bất kỳ và mở trình **Đo & Chỉnh thân đốt** để kiểm tra chi tiết trên mặt phẳng `256×256` chuẩn hóa:

1. Chỉnh dịch chuyển, góc xoay hoặc độ nghiêng mặt phẳng cắt (`BodyPlane`), hoặc giữ mặt phẳng mặc định.
2. Tinh chỉnh mask thân đốt bằng công cụ đa giác, cọ vẽ hoặc nút tự động tách thân đốt và đặt 6 mốc `AS..PI`.
3. Kéo chỉnh từng mốc trong 6 mốc chiều cao (`Ha`, `Hm`, `Hp`); hệ thống tự động tính lại phân loại AO Spine 3 Trụ cột và cập nhật xếp hạng liên đốt.
4. Mở tab nâng cao (`BodyAdvancedTab`) để chạy **Monte Carlo diện tích** (`100–10,000,000` điểm, tự động phát hiện Điểm Cùi chỏ) hoặc tìm ứng viên **LoG**.

## 5. Xác nhận lâm sàng và xuất báo cáo

1. Kiểm tra phân loại gợi ý, chọn nhãn xác nhận của bác sĩ và ghi chú chuyên môn (nếu cần) rồi bấm **Xác nhận**.
2. Tải báo cáo **HTML** độc lập cho bệnh nhân từ giao diện kết quả. Kết quả suy luận mang tính hỗ trợ nghiên cứu và cần được bác sĩ kiểm tra trước khi kết luận.
