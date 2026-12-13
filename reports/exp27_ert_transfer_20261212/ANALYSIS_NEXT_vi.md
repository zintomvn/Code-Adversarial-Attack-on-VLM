# Exp27 — đánh giá tình hình và các vấn đề

Ngày 12/12/2026. Nguồn: [RESULTS_vi.md](RESULTS_vi.md), `outputs/exp27_ert_transfer_20261212/` (summary, held-out, 240 điểm judge). Phân tích lại local, không gọi model hay API.

## 1. Đã chứng minh được gì

- **ERT tốt hơn nhánh không local trên encoder held-out:** ΔM = +0,0081, CI95 [+0,0024; +0,0138], thắng 31/40 cặp. Đây là bằng chứng transfer đầu tiên của chuỗi local-alignment không chỉ nằm trong không gian surrogate.
- **Lợi ích cấu trúc lặp lại trên cặp mới** (H6 33/40).

## 2. Vấn đề

| # | Vấn đề | Bằng chứng | Hệ quả |
|---|---|---|---|
| P1 | **Chưa so với baseline của paper** | MPC chỉ có số tổng của phiên cũ trên cohort khác (MPC200, raw đã mất); PRAF chưa từng chạy trong pipeline này | Chưa thể nói mạnh hơn MPC hay PRAF |
| P2 | **ERT chưa hơn OT rõ ràng** | ΔM C−B +0,0022, CI chứa 0; ERT thua OT trên InternVL3 và SO400M | Phần mới riêng của ERT (entity, relation) chưa được tách khỏi "có local OT" |
| P3 | **Thước đo bị trần** | ASR ≥0,5: 79/80, 79/80, 80/80. Điểm judge chỉ có 7 mức (0,4–1,0), 84% điểm là 0,7–0,9 | Chênh 0,02 AvgSim cần khoảng 130–200 cặp mới chắc; ASR ≥0,5 không phân biệt được phương pháp |
| P4 | **Held-out chỉ dự báo yếu điểm caption** | Spearman(M, judge) = 0,27 trên 120 lượt; Spearman(ΔM, ΔAvgSim) C−A = 0,30 (p = 0,06) | Không thay judge bằng M; M chỉ là thước đo phụ |
| P5 | **Lỗi còn lại là lỗi chi tiết, không phải lỗi chủ thể** | Ở các cặp điểm thấp, VLM đều nói đúng chủ thể nhưng sai thuộc tính, số lượng hoặc chữ ("red sprinkles", "two donuts", "blue ribbons", "Pied Bull Yard"), hoặc bịa bối cảnh ("stone archway", "mosaic table") | Hướng cải tiến tiếp theo phải nhắm vào thuộc tính và bối cảnh, không phải định vị entity |
| P6 | **Nhiễu bị đọc thành hoa văn** | Qwen3-VL thêm từ hoa văn mới ("patterned", "mosaic", "ornate"…) ở 15–18% caption ảnh tấn công; các caption đó thấp hơn khoảng 0,06–0,14 điểm | Một nguồn mất điểm đo được, chưa phương pháp nào xử lý |
| P7 | **Không phải do rò rỉ nội dung ảnh nguồn** | Chỉ 1–3% caption chứa danh từ riêng của caption nguồn | Không cần thêm loss đẩy khỏi nguồn ở mức local |
| P8 | **Đồ thị entity còn tách thủ công** | 60 đồ thị viết tay từ caption LLaVA | Phải tự động hóa trước khi chạy trên cặp ≥100 |
| P9 | **Chưa có VLM đóng** | GPT-5 trả 404 với tài khoản hiện tại | Paper MPC, PRAF, O-Attack đều báo GPT/Claude/Gemini |

ERT giúp ở cặp 2 entity (C−A +0,029) và 3 entity (+0,019), nhưng không giúp ở 3 cặp 4 entity (−0,033). Mẫu quá nhỏ để kết luận; ghi lại để theo dõi.

## 3. Thứ tự giải quyết

1. **P1 trước tiên**, vì đó là ràng buộc của người dùng và là điều kiện để mọi claim có nghĩa: Exp28 so ERT với MPC và PRAF chạy bằng code gốc, trên cùng ảnh, cùng ε = 16/255, cùng 300 bước, cùng VLM và judge, trong cùng một phiên. [Thiết kế Exp28](../exp28_head2head_20261212/DESIGN_vi.md).
2. **P5 và P6 là hướng novelty tiếp theo** (Exp29): ràng buộc thuộc tính gắn với entity và chặn nhiễu bị đọc thành hoa văn. Exp28 đo sẵn tỷ lệ lỗi thuộc tính và hoa văn của từng phương pháp để biết hướng này có đáng làm không.
3. P3, P9 xử lý trong thiết kế đo của Exp28: báo thêm ASR ≥0,7, tăng số cặp, VLM đóng khi người dùng chọn được model.
