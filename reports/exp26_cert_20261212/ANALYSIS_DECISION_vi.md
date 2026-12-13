# Exp26 — phân tích và quyết định tiếp theo

Ngày 12/12/2026. Nguồn số: [RESULTS_vi.md](RESULTS_vi.md), lấy từ output notebook đã lưu (làm tròn). Raw trajectory, PNG và ZIP đã mất khi sandbox MoLab khởi động lại, nên không có CI theo cặp và không đo held-out lại được trên ảnh Exp26.

## 1. Kết quả chính

| Nhánh | D ↓ | cos(O, local) 151–300 | conflict mass G / O | entity | relation |
|---|---:|---:|---:|---:|---:|
| Exp16 (lịch sử) | 0,1873 | — | — | — | — |
| A 10V | 0,1741 | — | — | 0,708 | 0,621 |
| B 10V+OT | 0,1702 | 0,004 | 0,303 / 0,143 | 0,736 | 0,655 |
| C 10V+ERT | **0,1698** | **0,036** | 0,196 / 0,067 | **0,827** | **0,787** |
| D 10V+CERT | 0,1720 | 0,033 | 0,038 / 0,012 | 0,805 | 0,761 |

## 2. Diễn giải

1. **Conflict local–OSR của Exp22 đã biến mất trước khi cần đến chi phí conflict.** Exp22 có cos(O, local) = −0,156, âm ở 20/20 cặp. Ở Exp26, mọi nhánh có local đều có cos(O, local) ≈ 0 đến +0,04. Khác biệt chung của B/C/D so với Exp22: nút transport lấy từ ảnh đích, token được trừ tâm c = trung điểm nguồn–đích, và 10 view. Điều này ủng hộ giả thuyết trong DESIGN: conflict của Exp22 đến từ cách chọn cặp ghép theo độ giống với nguồn, không phải bản chất của local loss.
2. **Chi phí conflict hoạt động đúng về cơ chế nhưng không có ích.** CERT giảm conflict mass xuống còn khoảng 1/5 (G 0,196→0,038; O 0,067→0,012), nhưng cos(O, local) ở pixel không tăng (0,036→0,033); entity, relation và D đều kém ERT một chút; CERT > ERT chỉ ở 9/20 cặp. Đổi nút nhận khối lượng không làm gradient local ở pixel thẳng hàng hơn với O, vì gradient đó là tổng qua nhiều cặp và đã gần trực giao với O. H2 = UNCLEAR theo luật, nhưng mọi chỉ số đều chỉ cùng một hướng: **loại chi phí conflict, không tinh chỉnh để cứu** (đúng luật đã khóa).
3. **ERT là thành phần duy nhất có tín hiệu.** So với A: entity +0,12, relation +0,17, và D còn giảm 0,004. Local ở cường độ 0,3‖G+O‖ không làm hại mục tiêu global. Cùng cơ chế OT nhưng nút k-means (B) chỉ được +0,03/+0,03, nên phần lớn lợi ích đến từ cấu trúc entity–relation, không phải từ việc có thêm local loss.
4. **Nhưng mọi số trên vẫn nằm trong không gian của ba CLIP tối ưu.** Entity/relation recovery đo bằng đúng các nút mà L_E, L_R tối ưu, nên H3 PASS một phần là vòng tròn. D cũng là proxy surrogate. Chưa có bằng chứng ERT giúp transfer sang encoder hay VLM khác.
5. **H1 PASS (−0,013 so Exp16)** đo cả gói 10 view + trung bình 10 crop đích + trọng số đều, so với Exp16 chạy ở phiên khác. Chấp nhận 10 view làm nền cho các thí nghiệm sau, không gọi đây là đóng góp mới (O-Attack đã dùng 10 view).

## 3. Quyết định

- **Gate H2 & H3 không đạt → không mở rộng CERT.** Bỏ chi phí conflict khỏi phương pháp.
- **ERT là giả thuyết mới, nảy ra sau khi xem dữ liệu Exp26**, nên phải kiểm chứng trên **cặp mới** và bằng **thước đo độc lập**. Đó là Exp27: A (10V), B (10V+OT), C (10V+ERT) trên FOA 20–59 (40 cặp chưa dùng để ra quyết định), đo bằng ba encoder held-out (CLIP-L/14-336, SigLIP2-base, SO400M), rồi caption Qwen3-VL-8B và InternVL3-8B trong cùng lượt; chấm gpt-4o-mini chỉ khi người dùng đồng ý. Thiết kế: [Exp27 DESIGN_vi.md](../exp27_ert_transfer_20261212/DESIGN_vi.md).
- **Bài học vận hành:** kết quả 5 giờ chạy mất vì không tải ZIP ngay khi xong, và nút tải dùng dữ liệu lazy nên chết theo kernel. Exp27 phải in kèm một ZIP tóm tắt < 2 MB dạng inline trong output (lưu cùng notebook), chạy caption ngay trong cùng supervisor, và executor phải tải về ngay khi thấy phase=done.
