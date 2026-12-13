# Exp19 — loss theo bước và thời gian dự kiến

Notebook chính chủ: https://molab.marimo.io/notebooks/nb_ST3mnHC73tUQAvKzGkhY9b

Đã render dashboard trên notebook lúc **21:50:48 (+07), 11/12/2026**: 6/20 lượt production hoàn tất, cả hai lane đang chạy `E19_a2_m09`, cặp 0000 và 0010 đều ở bước 102/300. Không khởi chạy lại attack.

Dashboard tách ba phép đo: loss tối ưu ngẫu nhiên G+O, G+O trên bộ view cố định (`panel_total`), và khoảng cách đích cố định D. Vẽ riêng từng cặp, không làm mượt hoặc lấy trung bình trên các cohort chưa đầy đủ. Loss proxy không chứng minh caption/ASR tốt hơn.

Runner mới nhất `h57_ops_cur_zz20261211T145100Z_exp19_live.py` chỉ đọc dữ liệu, cập nhật tại 0/30/60 giây rồi dừng. Chạy lại cell hiện có để xem ba lần cập nhật tiếp theo. Không thêm cell, không sửa code attack, không dừng worker. Runner dùng các hàm từ `h57_ops_cur_zz20261211T145000Z_exp19_dashboard.py`; giữ cả hai file.

## Snapshot có thể tái lập

- Dữ liệu: `outputs/exp19_step_momentum_20261211/live_metrics.json.gz` và `live_metrics.json`, thời điểm 21:49:08 (+07).
- SHA256 file gzip: `97ae0197363636b3e5155b3ec98b43dcce2499dbacea62e758e625d24eae1102` (đã kiểm tra sau export).
- Biểu đồ: `exp19_live_loss_vs_step.png` và `.pdf`, cùng thư mục.
- Script tái lập: `plot_live_metrics.py`, chỉ đọc dữ liệu, không dùng model.
- ETA chi tiết: `live_eta_summary.json`.

## ETA và giới hạn

Tại snapshot, 6/20 lượt hoàn tất. Lane A còn 2665 bước trên tổng 12 lượt; lane B còn 1466 bước trên tổng 8 lượt. Tốc độ quan sát khi hai lane cùng chạy khoảng **1,47 giây/bước/lane**.

- Giữ tốc độ hiện tại cho toàn bộ lane chậm: khoảng **22:56 (+07)**.
- Ước tính trung tâm: **22:46 (+07)**, giả định phần cuối khi chỉ còn lane A có thời gian/bước bằng 65% hiện tại. Mức tăng tốc này là giả định, chưa đo.
- Khoảng kịch bản: **22:36–23:06 (+07)**, thay đổi tốc độ phần đuôi và ±15% tốc độ; cộng overhead 8 giây cho mỗi lượt còn lại của lane chậm và 30 giây phân tích cuối. Đây không phải khoảng tin cậy thống kê hay cam kết thời gian.

Snapshot và export chỉ gồm metrics/status, không có weights, secrets, ảnh hay lời gọi caption/judge. Thực nghiệm chưa kết thúc, chưa có kết luận giả thuyết.
