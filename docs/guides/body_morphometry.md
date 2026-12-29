# Đo hình dạng và diện tích thân đốt

Công cụ dùng CT và kết quả định vị đã lưu. Các phép đo thực hiện trên một mặt phẳng 2D, với vùng thân đốt do người dùng vẽ và xác nhận. LoG đề xuất tâm/thang đo để tham khảo; cần kiểm chứng hiệu quả trên dữ liệu dự án.

## Sử dụng trong Web Hybrid Demo (`BodyReviewEditor`)

1. Khởi chạy `.\start_web_backend.bat` (hoặc `.\start_web_dev.bat`), tải lên CT mới hoặc chọn ca mẫu đã cấu hình.
2. Sau khi hoàn tất định vị và phân loại sơ bộ, chọn đốt sống trong bảng xếp hạng và mở trình **Đo & Chỉnh thân đốt** (`BodyReviewEditor`).
3. Kiểm tra mặt phẳng sagittal ban đầu từ tâm mask toàn đốt. Điều chỉnh dịch chuyển (`offset_mm`), góc xoay (`yaw_deg`) hoặc độ nghiêng (`tilt_deg`) rồi áp dụng mặt phẳng cắt mới (`BodyPlane`).
4. Tinh chỉnh đường bao thân đốt bằng đa giác hoặc cọ vẽ, hoặc kích hoạt tự động tách thân đốt và đặt 6 mốc `AS..PI`; hệ thống tự động tính lại phân loại AO Spine 3 Trụ cột và cập nhật xếp hạng liên đốt. Đường nét đứt xanh là toàn đốt để tham khảo.
5. Trong tab nâng cao (`BodyAdvancedTab`), chạy **Tìm ứng viên blob LoG** để tham khảo tâm thân đốt trên thang đo mm (không tự động biến ứng viên LoG thành mask).
6. Mở **Đo chiều cao · 6 mốc** để kéo chỉnh 6 điểm: trước–trên (`AS`), trước–dưới (`AI`), giữa–trên (`MS`), giữa–dưới (`MI`), sau–trên (`PS`), sau–dưới (`PI`). Chiều cao là khoảng cách Euclid mỗi cặp điểm trong mm; thiếu mốc sẽ đưa đốt về trạng thái chưa đủ 6 mốc.
7. Chọn nhóm tuổi nếu biết, cấu hình **Monte Carlo diện tích** (`100–10,000,000` điểm và seed), chạy đo thân đốt, kiểm tra kết quả và bấm **Xác nhận** để lưu phiên đo vào `storage/jobs/<job_id>/body_sessions/` (hoặc `data/output/<slug>/do_than_dot/` khi chạy batch CLI).

## Trạng thái và thao tác nền

- Trạng thái mỗi đốt phân biệt chưa kiểm tra, đã xác nhận, có cảnh báo và chưa đủ 6 mốc; thay đổi mask, mốc hoặc nhóm tuổi tự động hủy trạng thái xác nhận cũ và tính lại chỉ số liên đốt (`SpineSession`).
- Tác vụ đo MC diện tích và tìm LoG chạy qua API bất đồng bộ của Web Backend; giao diện khóa nút bấm trong lúc tính toán và hiển thị biểu đồ hội tụ ngay khi hoàn tất.
- Khi nạp lại phiên đo từ `storage/jobs/` hoặc thư mục kết quả đã lưu, backend đối chiếu `ct_fingerprint` và chữ ký vùng để bảo đảm khớp CT nguồn.

## Định nghĩa phép đo

- Mặt phẳng có gốc tại tâm pixel (0,0), hai trục đơn vị trong LPS và spacing mm. Trục ngang chủ yếu hướng trước → sau, trục dọc hướng dưới → trên. CT nội suy tuyến tính; nhãn nội suy nearest-neighbour. Các pixel nằm ngoài trường chụp không được đưa vào mask thân đốt.
- Mask đo là tập hợp các ô pixel đầy đủ. Diện tích tham chiếu bằng số pixel × spacing ngang × spacing dọc; đây là tham chiếu trên mask số. Đường bao thủ công cần được chuyên gia đối chiếu để đánh giá giải phẫu.
- Ellipse có cùng moment bậc hai với vùng, tính cả diện tích ô pixel. Ellipse không bảo đảm bao kín mask; hướng được cảnh báo khi hai trục gần bằng nhau.
- Hộp bao vuông được căn theo các trục moment và bao toàn bộ ô pixel; không phải thuật toán tìm hộp có diện tích nhỏ nhất. Tỷ lệ lấp đầy bằng diện tích mask / diện tích hộp vuông. Solidity bằng diện tích mask / diện tích bao lồi của các ô pixel. Các thành phần rời và lỗ trong mask được giữ nguyên.
- Cao/rộng là tỷ lệ kích thước dọc/ngang của vùng trong mặt phẳng giải phẫu đã xác nhận, trước khi căn ellipse. Tỷ lệ trục ellipse được lưu riêng.
- Ảnh 256 × 256 được căn theo tâm và trục moment, co giãn đồng đều, thêm nền -1024 HU ngoài mask thân đốt. JSON lưu ma trận chuyển từ pixel chuẩn hóa về mm trên mặt phẳng. Các đặc trưng được đo trước khi thu nhỏ.
- MC diện tích lấy điểm độc lập, đều trong hộp bao vuông; điểm thuộc mask khi rơi vào một ô pixel được đánh dấu. Báo K/N, diện tích, seed, sai lệch so với đếm pixel, sai số chuẩn và khoảng Wilson 95% cho sai số lấy mẫu. Có các mốc hội tụ dày đặc từ 100 đến 10 triệu điểm; thuật toán tự động phát hiện Điểm Cùi chỏ (Elbow point) nơi Monte Carlo bắt đầu hội tụ ổn định. Tăng N không bảo đảm mọi lượt đều gần giá trị tham chiếu hơn.

Các cảnh báo gồm mask nhỏ, chạm biên mặt phẳng/trường CT, nhiều thành phần, hướng ellipse chưa ổn định, thiếu mốc, thiếu nhóm tuổi, tỷ lệ chiều cao trước/sau bất thường (ngoài 0.80–1.30) hoặc tỷ lệ giữa/sau thấp (< 0.80). Sửa mask/mốc/nhóm tuổi sẽ hủy xác nhận và phép đo cũ. Đổi seed hoặc số điểm xóa bảng đo để tính lại. Đổi thông số LoG bỏ các ứng viên cũ và báo cần chạy lại; chạy LoG giữ bảng đo trên mask. Sigma nhỏ nhất được giới hạn theo spacing mặt phẳng.

Mở lại vùng phải khớp fingerprint CT và chữ ký vùng. Số điểm, seed và cấu hình LoG được khôi phục; các ô dịch/xoay khớp mặt phẳng tạo bởi công cụ. Mặt phẳng tùy chỉnh không biểu diễn được bằng các ô này có nhãn riêng, vẫn giữ geometry đã lưu. Các bản schema 1 cũ lấy N/seed từ báo cáo cùng chữ ký vùng. Seed nhập số nguyên không âm đến 2^63−1. Bấm Đo để tính lại bảng từ dữ liệu hiện tại.

## Kết quả lưu

- `region.json`, `body_mask.npy`: vùng và mặt phẳng có thể mở lại, nguồn Baseline/Consensus, nhóm tuổi và trạng thái duyệt. Không lưu đường dẫn nguồn hay định danh bệnh nhân.
- Sau khi xác nhận: `measurements.json`, `features.csv`, `normalized_ct.npy`, `normalized_mask.npy`, `preview.png`, `report.html`.
- Nếu có ứng viên LoG: thêm `blob_candidates.png`; có thể ẩn/hiện ứng viên trong cửa sổ chỉnh vùng.
- Nút Lưu 1-click tự động lưu vào `data/output/<slug>/do_than_dot/<level>_<timestamp>_<uuid>/` tạo phiên bản mới để lưu lại lịch sử đo (Audit Trail); nút Lưu khác… cho phép chọn thư mục tùy ý. Giữ các kết quả chứa ảnh bệnh nhân trong `data/` và không commit.

Tính lại từ vùng đã xác nhận, không chạy lại TotalSegmentator:

```powershell
.\.venv\Scripts\python.exe -m tools.analyze_vertebral_body --input data/processed/case_demo/ct_hu.npy --region data/output/benh_nhan_mau/do_than_dot/L1_example --output data/output/benh_nhan_mau/do_than_dot/L1_recomputed --samples 100000 --seed 42
```

## Kiểm chứng LoG

LoG dùng `LaplacianRecursiveGaussian` của SimpleITK với chuẩn hóa theo thang đo và sigma trong mm. Cường độ được giới hạn cố định [-200, 1500] HU rồi đưa về [0,1]; thuật toán tìm blob sáng và cực đại qua không gian/thang đo, không áp bộ lọc độ tròn/độ lồi. Vùng ứng viên là ROI hộp bao đã chiếu lên mặt phẳng và giới hạn bởi trường CT. [API SimpleITK](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1LaplacianRecursiveGaussianImageFilter.html).

Để đánh giá, chuẩn bị các vùng thân đốt được duyệt trên cùng CT, chọn trước ngưỡng khoảng cách tâm và khóa tham số bằng dữ liệu validation độc lập. Ví dụ dưới đây dùng ngưỡng thử nghiệm 5 mm, chưa phải tiêu chuẩn của dự án:

```powershell
.\.venv\Scripts\python.exe -m tools.evaluate_body_blobs --input data/processed/case_demo/ct_hu.npy --regions data/output/benh_nhan_mau/do_than_dot/L1_example --output data/output/benh_nhan_mau/do_than_dot/blob_evaluation.json --tolerance-mm 5 --min-sigma-mm 2 --max-sigma-mm 12 --threshold 0.03
```

Báo cáo ghi tỷ lệ ROI có ứng viên trong ngưỡng so với tâm mask được duyệt, sai số tâm gần nhất, số ROI không có ứng viên và số ứng viên dư. Các vùng trong một bệnh nhân có tương quan; các chỉ số này chưa phải sensitivity lâm sàng. Không tự động biến ứng viên LoG thành mask thân đốt.

## Phạm vi kiểm chứng

Các test dùng hình tổng hợp để kiểm tra geometry, công thức đo, bảo toàn tỷ lệ, tái lập MC, LoG, lưu/mở lại và tích hợp 3 Trụ cột AO Spine (`BodySession`/`SpineSession` và Web Backend). Phân loại AO Spine đã tích hợp `5-Fold Ensemble`, Option 4B (`loc_only`, `Fixed-80`) và hiệu chỉnh xác suất (`T_prod = 1.4788`), đánh giá trên `N = 52` ca 5-Fold OOF và `N = 97` ca Production 8 thư mục (`main` `c705c4a`), giữ nguyên nguyên tắc cần bác sĩ kiểm tra và xác nhận kết quả.
