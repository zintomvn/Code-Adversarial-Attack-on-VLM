# Exp22 — local image alignment

**Đã hoàn tất A2: attack 20 mẫu × 300 bước và caption/evaluation trên ba VLM.** [Kết quả cuối và kết luận giả thuyết](RESULTS_vi.md): AvgSim 0,7167 và ASR ≥ 0,5 bằng 55/60; baseline 0,7300 và 56/60. Centered-profile không đạt pilot materiality gate, không chạy dài. Phương pháp chưa đạt mục tiêu cải thiện tổng thể.

Mục tiêu: kiểm tra liệu local image–image alignment có cải thiện đồng thời AvgSim và ASR so với baseline OSRT + Local OT và Exp1 trên cùng 20 cặp FOA hay không.

- [Protocol và các giới hạn diễn giải](RUN_PROTOCOL.md).
- [Review độc lập](CPU_REVIEW.md).
- [Actual pilot: chỉ A2 đạt materiality](ACTUAL_PILOT_REVIEW.md).
- [Code thí nghiệm](../../src/exp/exp22_slcg_image_alignment/).

Hai nhánh chính giữ global loss, OSRT, ADV crop, target crop, photometric views và optimizer của Exp1. Nhánh A2 thêm squared Euclidean patch loss; nhánh C thay metric bằng centered target-prototype profile. Local branch chỉ dùng image features; global fusion cũ vẫn có text.

Đây là kiểm tra một phần của [thiết kế SLCG](../image_alignment_redesign_20261204/DESIGN_vi.md): dùng projected patches và teacher từ full clean target. Năm target views chỉ phục vụ diagnostic, chưa triển khai stable multi-view teacher bank. Không gọi lượt chạy này là kiểm chứng toàn bộ thiết kế.

Lambda được khóa bằng 1 ở cả hai nhánh. Độ lớn của hai metric chưa được cân bằng; phải đọc gradient norm và tỷ lệ actual update thay đổi để phân biệt ảnh hưởng của scale với geometry. Pilot kiểm tra tính đúng và mức tác động, không chứng minh hiệu quả caption.

Tất cả encoder execution và GPU smoke phải chạy trong MoLab. Chỉ khởi chạy production sau khi source review, synthetic tests, GPU pilot và checkpoint readback đạt yêu cầu. Trạng thái chạy thực tế và dự toán chỉ được ghi từ log đã quan sát; không suy ra từ việc upload thành công.

Khối lượng tối đa dự kiến: 2 nhánh × 20 cặp × 300 bước = 12.000 bước attack, sau đó 120 caption mới và 120 lượt judge trên ba VLM nếu hai nhánh hoàn tất. Clean-target references và baseline được tái sử dụng theo identity đã kiểm tra. Ước lượng thời gian phải cộng riêng teacher preparation, diagnostic probes, captioning và evaluation; chi phí tiền cần đơn giá GPU/API thực tế.
