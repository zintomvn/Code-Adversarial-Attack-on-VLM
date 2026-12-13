# Exp8 pilot: không đạt gate xử lý gradient conflict

Hai cặp0000/0001 hoàn tất300 bước mỗi cặp trên MoLab; đủ600 dòng, verifier và checkpoint đọc lại đạt. Gate đã khóa trước dữ liệu: actual directional harm normalized>1e-6 ở ít nhất5% bước, cộng ít nhất một finite probe cùng bước/cùng component tăng loss>1e-5.

Kết quả tái tính độc lập: chỉ5/600 bước (0,8333%) có directional harm, tất cả thuộc O. Mười probe cùng view/reference/weights đều giảm cả G và O; không có probe đủ điều kiện tăng loss. Tại pair0000step299, đạo hàm dự báo O tăng nhẹ nhưng finite-step O thực tế giảm0,02048; không thể thay actual finite change bằng dấu gradient dot.

Gate FAIL. Không triển khai production Exp9/Exp10 theo protocol; không đổi ngưỡng để giữ giả thuyết. Shadow Exp9 tại10 checkpoint:0fallback,9fastpath,1projection7iterations. Solver hoạt động về số học nhưng pilot chưa cho thấy nhu cầu material để chạy dài.

Exp11 giữ toàn bộ crop/loss/controller Exp1, chỉ alpha0,5, tiếp tục20cặp×300 và caption/evaluation3VLM. Đây là đối chứng từ diminishing returns/jitter đã đo của Exp1, chưa có bằng chứng vượt baseline. E8pilot chỉn2 nên không bác bỏ conflict ở mọi ảnh; nó không đạt điều kiện triển khai đã định trước của nhóm này.

Trạng thái thực20:31:50 UTC+7: pipeline19750, worker21464; Exp11pair0000step19/300. Root đã kiểm tra trực tiếp600 dòng local và10finite probes, khớp review độc lập. Không dùng judge hoặc thay embedding để quyết định gate.

Raw pilot ZIP SHA256: `37d3b63c499152ef9c402c408abd3377933adc48103ed98a31f787b72029cdd2`. Raw local: C:/Users/Mario/Documents/ResearchReports/osrt_exp8_onward_20261202/pilot/. Decision và review JSON cùng thư mục report.
