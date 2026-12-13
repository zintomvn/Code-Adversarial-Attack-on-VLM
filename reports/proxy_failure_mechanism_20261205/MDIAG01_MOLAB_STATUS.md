# MDIAG01 — MoLab hoàn tất

Hoàn tất lúc **00:46:26 ngày 05-12-2026, giờ Bangkok**. Smoke pair 0000 được review rồi tái sử dụng; worker tiếp theo chỉ đo thêm 0006 và 0010. Không chạy lại attack, không gọi caption/judge, không tải model mới và không lưu ảnh candidate. Ba surrogate đúng revision đã ghim được nạp từ cache MoLab; không có model weights trên máy local.

Smoke mất 13,14 giây; worker hai mẫu còn lại mất 18,32 giây tính từ lúc khởi tạo. Tổng model-process wall time khoảng 36 giây khi cộng startup/exit. Khoảng 249 giây từ lúc bắt đầu smoke đến khi hoàn tất bao gồm thời gian chờ review, trong cùng deadline 20 phút đã khóa. Không suy đây là GPU kernel profiling hoặc chi phí USD; giao diện không hiển thị đơn giá.

Cả ba mẫu có logged-D parity error khoảng `9.93e-9`; sai số tách scalar/gradient G và công thức target đều trong tolerance. Mỗi mẫu có 16 finite probes; output JSON ghi atomically. Ảnh source/target/ADV và row300 được kiểm tra hash trước encode; chỉ đọc các endpoint đã lưu.

Kết quả chính xác từng byte nằm tại [mdiag01_results](mdiag01_results/). [ZIP kết quả và provenance](C:/Users/Mario/Documents/ResearchReports/mdiag01_endpoint_20261205/mdiag01_complete.zip): 945,293 byte, 22 members, SHA `ccba4f6308666a72cc7b8b9a95292f9548014f248bb8438b6ad38681d39335b2`. Đã kiểm tra CRC/SHA từng member, đọc lại archive thực tế từ persistent-cache pickle tại MoLab, rồi tải và xác minh lại local. Không chứa model weights. SHA byte gốc của pair 0000 khớp `8a0265221956a4e8543d7c4550328aef52eb3cef63ed583c4bb98dfd28a2f19d`.

Kiểm tra export lúc **00:49:00**: không còn worker/supervisor diagnostic, GPU 0 MiB và 0% utilization. Notebook giữ đúng ba cell; bảng tiến độ cập nhật 10 giây và hiển thị complete. Download Exp22 và E1 raw được khôi phục vẫn có sẵn; các artifact cũ không bị xóa.

Đồng thời đã khôi phục **20 × 300 = 6.000 dòng raw Exp1 cũ** từ persistent pair cache, không encode hay chạy attack lại. [Biên nhận khôi phục](e1_recovery_receipt.json), [kiểm tra local](e1_recovery_local_verification.json). ZIP được khôi phục có SHA `21f9e7f8536c68070402f3ceab233f7b14cb86bff863fa14b7849bcff9e2236a`; đây là archive mới đóng gói lại dữ liệu cũ, không phải byte-identical archive E1/E2 145 MB trước đây.

[Export receipt](MDIAG01_EXPORT_RECEIPT.json) · [Kiểm tra local](MDIAG01_LOCAL_VERIFICATION.json) · [Giá trị tóm tắt](MDIAG01_HEADLINE.json). Diagnostic này chỉ đo surrogate neighborhood và geometry trên ba mẫu được chọn sau khi biết outcome; không xác nhận lợi ích caption hay tính đại diện cho toàn bộ tập ảnh.
