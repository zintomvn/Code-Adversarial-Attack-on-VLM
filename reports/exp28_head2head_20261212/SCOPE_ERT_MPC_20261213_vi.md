# Exp28 — phạm vi ERT và MPC theo yêu cầu ngày 13/12/2026

**Yêu cầu người dùng:** “bỏ PRAF ra”. Từ thời điểm này, Exp28 chỉ so ERT với ảnh MPC đã lưu, trên 100 cặp FOA 0–99. Bản thiết kế và spec ba phương pháp được giữ nguyên trong các file `*_WITH_PRAF_ORIGINAL*`; log lỗi PRAF vẫn được bảo toàn.

**Mục tiêu nghiên cứu:** kiểm tra ERT có cải thiện caption similarity so với MPC trên cùng nguồn/đích, epsilon 16, caption model và rubric judge hay không. Không có PRAF trong mẫu số, bảng xếp hạng hoặc verdict hiện hành.

- Không chạy lại ERT đã hoàn tất hoặc attack MPC. Dùng receipt, ảnh và log đã có nếu hash, cohort và giới hạn nhiễu hợp lệ.
- Phạm vi hiện tại: 100 ảnh ERT và 100 ảnh MPC. Mỗi VLM có 100 clean-target reference của chính nó và 200 caption attack, tổng 300 caption/VLM. Bốn VLM là Qwen3-VL, InternVL3, Gemma-4-E4B, GPT-5.4 theo protocol đã thực thi.
- Đủ dữ liệu nghĩa là 1.200 caption và 800 điểm gpt-4o-mini, 100 điểm mỗi cặp method–VLM. Nếu các điểm này đã có, không gọi lại API. Điểm thiếu/lỗi phải ghi rõ, không thay bằng 0.
- Audit độc lập theo phạm vi mới: 200 receipt/ảnh cuối, source/target hash, caption identity và cùng reference mỗi VLM/pair, điểm hữu hạn [0,1], đầy đủ phương pháp/cặp/VLM. Trạng thái global lỗi của lượt ba-method không được đổi thành PASS giả; dùng trạng thái riêng cho scope giảm sau audit.
- Chỉ số chính: AvgSim gộp bốn VLM, cân bằng theo cặp. Báo riêng từng VLM, ASR >=0,5 và >=0,7, các nhóm 0–19 / 20–59 / 60–99, held-out nếu đủ dữ liệu.
- H8 giữ nguyên ngưỡng đã đặt: ERT−MPC >= +0,02, cận dưới bootstrap CI95 >0 (10.000 lần, seed 0), và chênh lệch trên 60–99 >0. Thiếu VLM/cặp phải đánh dấu tạm thời; không thay bằng kết luận đầy đủ.
- H9 là `NOT_APPLICABLE`: PRAF đã được loại theo yêu cầu người dùng, không đánh giá hay suy kết quả thắng/thua đối với PRAF.
- Lưu rõ đây là thay đổi phạm vi sau khi lượt cũ đã chạy và báo riêng 60–99 chưa dùng chọn ERT. Không đổi loss/surrogate/hyperparameter hoặc đánh giá lại để cứu kết quả.
- Bảo toàn ZIP summary bằng dữ liệu nhúng có SHA; xuất score/caption/raw audit trước mọi thay đổi notebook. Chỉ chạy bù đúng item thực sự thiếu nếu cần và có cache chống trùng.
