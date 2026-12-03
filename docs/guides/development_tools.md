# Công cụ phát triển

Luồng vận hành chính dùng Web Hybrid Demo (`start_web_backend.bat` / `start_web_dev.bat`) hoặc Desktop GUI (`start_demo.bat` mở `apps.demo` và `apps.body_review`). Các công cụ CLI dưới đây phục vụ thao tác dữ liệu, định vị và đánh giá riêng:

| Lệnh `python -m ...` | Mục đích |
|---|---|
| `tools.inspect_dicom` | Kiểm tra series, HU và geometry |
| `tools.audit_dataset` | Tổng hợp dataset, đối chiếu nhãn phát triển |
| `tools.prepare_ct` | Chuẩn bị HU array và metadata hình học |
| `tools.validate_annotation` | Kiểm tra schema annotation 3D |
| `tools.localize_vertebrae` | Suy luận TotalSegmentator và MC nhiễu HU tùy chọn |
| `tools.render_localization` | Dựng lại preview từ kết quả phân đoạn đã lưu |
| `tools.analyze_vertebral_body` | Tính lại đặc trưng/diện tích từ vùng đã xác nhận |
| `tools.evaluate_auto_vs_manual` | Đánh giá tách thân đốt & 6 mốc tự động so với vùng thủ công |
| `tools.evaluate_body_blobs` | Đối chiếu ứng viên LoG với tâm vùng tham chiếu |

Thay `python` bằng `.\.venv\Scripts\python.exe` khi chạy PowerShell ở gốc
dự án. Mỗi lệnh có `--help`. Các viewer không tự ghi đè CT.

Xem [Windows](windows_integration.md), [định vị](vertebral_localization.md),
[đo thân đốt](body_morphometry.md) và [MC nhiễu HU](monte_carlo.md).
