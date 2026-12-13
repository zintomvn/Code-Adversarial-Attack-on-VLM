# Exp27 — ERT có transfer không? Kiểm chứng trên cặp mới bằng encoder held-out và VLM

Ngày 12/12/2026. Trạng thái: thiết kế, khóa trước khi chạy. Lý do: [phân tích Exp26](../exp26_cert_20261212/ANALYSIS_DECISION_vi.md).

**Mục tiêu nghiên cứu:** kiểm tra xem transport entity–relation (ERT) có làm ảnh tấn công khớp ảnh đích hơn **trên các model không dùng để tối ưu** hay không, so với cùng cấu hình 10 view không có local (10V) và với OT nút k-means kiểu FOA (OT). Benchmark dùng caption của từng VLM trên ảnh đích sạch làm chuẩn; gpt-4o-mini so chuẩn đó với caption của cùng VLM trên ảnh tấn công.

## 1. Vì sao cần Exp27

ERT là thành phần duy nhất có tín hiệu trong Exp26 (entity +0,12, relation +0,17, D −0,004 so 10V), nhưng mọi số đều đo trong không gian của ba CLIP tối ưu, và recovery đo đúng thứ L_E/L_R tối ưu. ERT được chọn **sau khi** xem Exp26 trên FOA 0–19, nên kiểm chứng phải dùng cặp khác: **FOA 20–59 (40 cặp)**, có ca khó 39.

## 2. Thiết lập

- Ba nhánh, code Exp26 giữ nguyên công thức: `E27A_10V`, `E27B_10V_OT`, `E27C_10V_ERT` (= E26A/B/C). Bỏ CERT. 300 bước, ε=16, α=1, μ=0, chiếu pixel như Exp16, 10 view, ρ_local=0,3.
- Tối ưu: ba CLIP surrogate như cũ (B/16, B/32, LAION g/14). Đo: **CLIP-L/14-336, SigLIP2-base-224, SigLIP-SO400M-384**, chỉ đo sau khi attack xong, không đưa vào tối ưu hay chọn tham số.
- Đồ thị entity–relation của 40 cặp tách thủ công từ caption LLaVA độc lập của ảnh đích (bank dev100), chỉ lấy thứ caption nói rõ, khóa hash trước khi chạy. Không dùng caption của VLM được đánh giá.
- Caption ngay trong cùng lượt (tránh mất ảnh nếu sandbox khởi động lại): Qwen3-VL-8B và InternVL3-8B, đúng giao thức benchmark đã dùng (prompt "Describe this image in one concise sentence, no longer than 20 words.", greedy, 64 token, revision ghim). Caption ảnh đích sạch của mỗi VLM làm chuẩn. **Chấm gpt-4o-mini và GPT-5 làm VLM thứ ba chỉ chạy khi người dùng đồng ý.**
- 120 lượt attack, 3 lane. Ước 5–7 giờ cho attack, cộng thời gian tải model và caption.

## 3. Quy tắc quyết định (khóa trước khi chạy, n=40)

Chỉ số chính M = trung bình trên ba encoder held-out của [cos(ảnh tấn công, ảnh đích) − cos(ảnh tấn công, ảnh nguồn)]. Khoảng tin cậy: bootstrap ghép cặp 10.000 lần, seed 0.

| Giả thuyết | Đạt khi | Loại khi |
|---|---|---|
| H4: ERT transfer tốt hơn 10V | ΔM(C−A) > 0, cận dưới CI95 > 0, **và** C > A ở ≥ 24/40 cặp | ΔM(C−A) ≤ 0 |
| H5: cấu trúc entity tốt hơn OT k-means | ΔM(C−B) > 0, cận dưới CI95 > 0, **và** C > B ở ≥ 24/40 cặp | ΔM(C−B) ≤ 0 |
| H6: lặp lại Exp26 trên cặp mới (surrogate) | entity và relation recovery C−A ≥ 0,05 ở ≥ 32/40 cặp | không đạt |
| H7 (chỉ khi được phép chấm): caption | điểm judge trung bình C − A ≥ +0,02 trên các VLM, cận dưới CI95 cụm theo cặp > 0 | C − A ≤ 0 |

Còn lại là UNCLEAR. Báo thêm từng encoder; một encoder ngược dấu thì ghi rõ.

- **H4 đạt (và H7 đạt nếu có chấm):** ERT thành phương pháp chính; chạy n=100 trên cohort MPC/FOA để so với Local OT, Exp1, Exp16 bằng judge.
- **H4 không đạt, H6 đạt:** lợi ích của ERT chỉ nằm trong không gian surrogate. Dừng hướng local-structure trên ba CLIP này; hướng tiếp theo phải nhắm vào chính khoảng cách surrogate → held-out.
- **H4 UNCLEAR:** quyết định bằng H7; nếu không có H7 thì không mở rộng.
- Không chỉnh tham số sau khi xem kết quả. So với Local OT/Exp16 n100 lịch sử chỉ là phụ (khác phiên, khác code).

## 4. Rủi ro

- Held-out margin có thể quá nhỏ giữa các nhánh (Exp26: chênh D trên surrogate chỉ 0,004). Ngưỡng dựa vào CI nên kết quả có thể là UNCLEAR.
- Định vị entity bằng CLIP vẫn nhiễu, nhất là B/32; vẫn lưu heatmap để xem.
- Caption cần bitsandbytes (nf4) và khoảng 35 GB model trong MoLab. Thiếu package thì dừng và hỏi, không tự cài.
- Đồ thị thủ công: 40 cặp, cần tự động hóa trước n=100.
