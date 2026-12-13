# Exp26 — kế hoạch chạy 20 cặp trên MoLab

Ngày 12/12/2026. Provenance: user — yêu cầu đổi thành 20 samples, đưa lên MoLab chạy attack và ghi log.

**Mục tiêu nghiên cứu:** kiểm tra tác động của 10 spatial view, entity–relation transport và chi phí conflict với G/O lên tối ưu và các phép đo bố cục. Không suy ra ASR từ loss surrogate.

- Cohort: 20 cặp FOA lịch sử ID 0–19, dùng đúng ảnh nguồn/đích và caption bank LLaVA độc lập. Graph chỉ trích nội dung được caption hỗ trợ; ghi rõ thủ công.
- Bốn nhánh E26A/B/C/D giữ nguyên công thức; 300 bước, alpha 1, momentum 0, epsilon 16. Tổng 80 lượt, 24.000 dòng JSONL production.
- Lane a: ID chẵn 0–18; lane b: ID lẻ 1–19. Mỗi lane 40 lượt. Exp16 tham chiếu dùng artifact đã lưu của đúng 20 cặp, không chạy lặp.
- Chuẩn bị và xác minh độc lập trên CPU với fake encoders, không tải hoặc dùng trọng số pretrained ở máy local. Tiny CLIP khởi tạo ngẫu nhiên chỉ được dùng trong test không có download.
- Verifier khóa hash code/input/graph/bundle/runner. Executor chỉ chạy bản PASS. Haiku được yêu cầu trong hướng dẫn nhưng không có trong phiên; dùng model khả dụng và ghi đúng model thực tế trong receipt.
- Kiểm tra MoLab không có Exp26 cùng fingerprint đang chạy. Tái sử dụng cache MoLab; chỉ tải checkpoint pin còn thiếu bên trong MoLab. Không tự cài package nếu chưa được phép.
- Smoke: cặp 0, bốn nhánh, ba bước. Kiểm tra đủ dòng, hữu hạn, giới hạn nhiễu, gradient hG/hO khác 0 đúng vị trí. Sửa lỗi phải build và xác minh lại trước production.
- Log mỗi bước được flush vào trajectory.jsonl. Notebook hiện stage, timestamp, lane/cặp/nhánh, step/300, G/O/L_E/L_R/D, cos(O,L), tiến độ /80, ETA và lỗi; refresh gọn mỗi 20 giây. Lưu log đầy đủ, status và receipt có hash. Kiểm tra bằng mắt log đã render trước khi bàn giao.
- Surrogate CLIP chỉ tối ưu. Held-out chỉ đo sau attack nếu đã cache MoLab, không tải mới và không đưa vào lựa chọn tối ưu. Không gọi caption/judge trong yêu cầu hiện tại.
- H1/H2/H3 theo DESIGN đã sửa trước chạy; tỷ lệ 80% là 16/20. Báo n hợp lệ, missing và khoảng bootstrap; không hạ ngưỡng vì thiếu dữ liệu. Lưu bản thiết kế 5 cặp để giữ lịch sử.
- Khi hoàn tất, kiểm tra 80 receipt và 24.000 dòng, ảnh các checkpoint đúng epsilon, SHA khớp. Xuất artifact không chứa weights, ghi kết quả và bổ sung tóm tắt giả thuyết vào reports/README.md.

Nếu sau này chấm caption, mỗi VLM dùng caption của chính nó trên ảnh target sạch làm chuẩn; gpt-4o-mini so caption ảnh tấn công với chuẩn đó. Không dùng chuẩn benchmark này làm caption bank xây attack.
