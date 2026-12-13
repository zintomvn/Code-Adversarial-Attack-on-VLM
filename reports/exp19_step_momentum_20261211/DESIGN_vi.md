# Exp19 — bước cập nhật lớn hơn và momentum trên nền Exp16

Ngày 11/12/2026. Trạng thái: đã thiết kế, **chưa chạy**. Tên Exp19 từng dùng cho ý tưởng "text margin" (03/12) nhưng ý tưởng đó chưa chạy; từ đây Exp19 là thiết kế này.

**Mục tiêu:** kiểm tra xem bộ tối ưu (không phải hàm loss) có đang giới hạn kết quả không. Lượt 5 cặp chỉ đo loss và gradient; chưa kết luận được AvgSim/ASR.

## 1. Điểm yếu đã đo

| Điểm yếu | Số đo | Nguồn |
|---|---|---|
| Cập nhật tự triệt tiêu | Bước 200–300 của Exp16: 48,3% số bước làm khoảng cách D tăng; thay đổi ròng chỉ bằng 7% tổng thay đổi | 20 quỹ đạo Exp16 lưu ở máy |
| Ngân sách ε dùng không hết | RMS nhiễu 10,0/16; 17,6% giá trị pixel có độ lệch ≥15. MPC: 12,1 và 41,7% | PNG Exp16 (20 cặp), MPC (200 cặp) |
| Góc ảnh gần như bỏ trống | RMS ở góc 16×16: Exp16 5,8; Local OT 5,7; MPC 12,9 | như trên |
| Bước nhỏ làm giảm điểm, dù D bằng nhau | α=1 hơn α=0,5: +0,063 [0,018; 0,112] ở 300 bước (E1−E11); +0,042 [0,012; 0,075] ở 600 bước (E14−E13), với D 0,1785 và 0,1790 | 20 cặp × 3 VLM, bootstrap theo cặp |

Giải thích khả dĩ: mỗi bước chỉ có một vùng crop, phủ khoảng 67% ảnh. Pixel ngoài crop có gradient 0 nên đứng yên, còn pixel trong crop đổi dấu theo crop của từng bước. MPC tích lũy momentum 0,9; Local OT, Exp1 và Exp16 đều để momentum 0 ([code MPC](../../src/MPCAttack/generate_adversarial_examples_MPCAttack.py)). MPC khác cả surrogate và loss, nên so sánh này chỉ gợi ý.

## 2. Vì sao chưa làm TC-MPSA hoặc TCGGA

Báo cáo n=100 đề xuất local alignment có vị trí (v3) và đồ thị ngữ nghĩa (v2). Cả hai là loss mới trên cùng ba surrogate. Sổ giả thuyết đã ghi SPAN, CTPL, MC3, CEN-OSRT, LOCAL_NCE và Exp22 đều không cho lợi ích. Exp19 rẻ hơn, kiểm tra bộ tối ưu trước; nếu bộ tối ưu đang dao động thì kết quả của loss mới cũng khó đọc.

## 3. Thiết kế 2×2

Giữ nguyên Exp16: loss G+O, crop, 5 photo view, caption LLaVA, ba CLIP, ε=16, 300 bước, phép chiếu pixel hợp lệ. Chỉ đổi hai yếu tố:

| Nhánh | α (pixel) | Momentum μ | Vai trò |
|---|---:|---:|---|
| `E19_a1_m0` | 1 | 0 | Đối chứng, trùng công thức Exp16 |
| `E19_a2_m0` | 2 | 0 | Kiểm tra bước lớn hơn |
| `E19_a1_m09` | 1 | 0,9 | Kiểm tra momentum |
| `E19_a2_m09` | 2 | 0,9 | Kiểm tra kết hợp |

Momentum: `m ← μ·m + g/mean(|g|)`, cập nhật theo `sign(m)`. Pixel ngoài crop giữ dấu momentum cũ nên vẫn được cập nhật, không tốn thêm lượt encoder.

**5 cặp (ID FOA → thứ tự trong MPC n=100):** 0→0, 10→2, 11→13, 12→24, 18→90. Cặp 0, 10, 11 có điểm thấp hoặc không ổn định; 18 có D cao nhất; 12 là ca dễ. Các cặp này thuộc cả hai cohort và có quỹ đạo Exp16 từng bước để đối chứng. Chọn lệch về ca khó nên không dùng để ước lượng ASR.

## 4. Đo gì

- **Loss:** G, O, D mỗi bước; G+O trên một bộ view cố định mỗi 10 bước, để đường cong không lẫn nhiễu crop.
- **Gradient:** norm G/O, cosine G–O, cosine với bước trước, tỷ lệ đổi dấu, hiệu suất đường đi trong cửa sổ 25 bước.
- **Nhiễu:** RMS toàn ảnh, tâm, biên, góc; tỷ lệ |δ|≥15.
- **Độ nhạy ở điểm cuối:** loss tăng bao nhiêu khi thêm nhiễu ±1, ±2, ±4 pixel.

Lưu PNG ở bước 100, 200, 300 để chấm caption sau.

## 5. Quy tắc quyết định (khóa trước khi chạy)

So từng cặp với `E19_a1_m0` ở bước 300:

- **Đi tiếp lên 20 cặp có caption:** D trung bình không xấu hơn quá 0,005, **và** RMS tăng ≥0,8 pixel hoặc hiệu suất đường đi (bước 201–300) ≥1,25 lần đối chứng.
- **Loại:** D xấu hơn trung bình >0,015, hoặc ≥4/5 cặp xấu hơn >0,01.
- **Còn lại:** chưa rõ, báo số và quyết định cùng nhau.
- **Phạm vi:** G, O, D đều đo trên ba CLIP dùng để tối ưu, nên các ngưỡng trên chỉ quyết định có chạy tiếp hay không, không phải bằng chứng về hiệu quả tấn công. Ở lượt 20 cặp, encoder held-out (SigLIP2-base, SO400M, CLIP-L) sẽ đo; mỗi VLM tự mô tả ảnh target sạch làm chuẩn và gpt-4o-mini chấm caption trên ảnh tấn công so với chuẩn đó.
- **Kiểm tra đối chứng:** G, O ở bước 1 lệch Exp16 đã lưu ≤0,001 và D cuối lệch ≤0,02. Nếu không đạt, chỉ so trong cùng phiên.

Nếu cả ba nhánh bị loại, giả thuyết về bộ tối ưu bị bác bỏ và hướng local alignment của v3 thành ưu tiên tiếp theo.

## 6. Rủi ro đã biết

- Momentum 0,9 từng trung tính trên FOA gốc (10 cặp, đo cosine SigLIP2 held-out, −0,0015 [−0,0115; 0,0076]). Nền đó chưa có photo view và OSR, cũng chưa chấm caption.
- Literature không thống nhất về bước lớn: [GI-FGSM](https://arxiv.org/pdf/2211.11236) cảnh báo bước quá lớn gây overfit. Bằng chứng ủng hộ α lớn ở đây đến từ chính dữ liệu của repo, 20 cặp, chưa hiệu chỉnh so sánh nhiều lần.
- Momentum trên crop đã có trong [M-Attack-V2](https://arxiv.org/abs/2602.17645) (Patch Momentum) và [MI-FGSM](https://arxiv.org/pdf/1710.06081). Exp19 là ablation, chưa phải đóng góp mới.
- D thấp hơn không bảo đảm điểm caption cao hơn; E13/E14 là phản ví dụ.
