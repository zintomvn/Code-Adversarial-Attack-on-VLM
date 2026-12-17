# Exp30 • Sàng lọc ERT và kiểm tra gán thuộc tính, vai quan hệ

Ngày 13/12/2026. **Mục tiêu nghiên cứu** là xác định liệu ERT có giữ được chi tiết của đúng thực thể và đúng vai trên nhiều VLM khi bỏ biến đổi độ sáng. Thử nghiệm đầu tiên chỉ sàng lọc độ mạnh của ERT và cách lấy crop trên surrogate. [Phân tích Exp27–28](ANALYSIS_vi.md) cho thấy thứ hạng proxy có thể khác hẳn thứ hạng caption.

## 1. Tách giả thuyết và đối chứng

- **T1.** Ở cùng 10 lượt mã hóa, dịch đối xứng quanh năm crop có giảm khoảng cách trên một tập view cố định so với năm crop lặp đôi và mười crop độc lập không? So riêng `shift` với `paired0`, rồi với `plain`, tại trọng số gốc. Nếu chỉ hơn `paired0`, độ đa dạng crop có thể giải thích kết quả. Nếu không hơn `plain`, ưu tiên cách đơn giản trong so sánh này.
- **T2.** Khi tắt cả hệ số cường độ và gain RGB, có cần đổi đồng thời tỷ lệ chuẩn gradient local ρ và hệ số loss quan hệ λ_R không? Dùng bốn góc dưới đây để ước lượng hiệu ứng riêng và tương tác. Hiệu ứng ρ là trung bình của hai chênh lệch cao trừ thấp ở λ cố định, tương tự cho λ. Tương tác là chênh lệch hiệu ứng ρ tại λ cao và thấp. Điểm giữa cho biết có dấu hiệu phi tuyến chung, không tách được độ cong từng trục.
- **T3.** Bổ sung tín hiệu có chủ sở hữu và vai có hướng có giúp giữ thuộc tính, quan hệ trong caption không? Trước tiên kiểm độ tin cậy trên ảnh sạch theo [cơ chế đề xuất](MECHANISM_vi.md). T3 chưa có trong mã T1/T2. Tín hiệu gán sai chỉ có nghĩa khi đã kiểm đúng định danh.

Không chạy lại Exp19 về bước và momentum. Không đổi nhánh Full hoặc chín ablation [Exp29](../exp29_ert_scale_ablation_20261213/DESIGN_vi.md). Cặp 20–27 đã có kết quả lịch sử, được chọn theo thứ tự ID từ đầu Exp27 cho dev. Chỉ cặp 27 trong tám cặp có node màu theo từ điển. **Không dùng tám cặp này để kết luận về màu.**

## 2. T1–T2 trên MoLab

| Cấu hình | 10 view phía ảnh đang tối ưu | ρ | λ_R |
|---|---|---:|---:|
| plain | 10 crop gốc | 0,30 | 0,50 |
| paired0 | 5 crop đầu, mỗi crop lặp hai lần | 0,30 | 0,50 |
| shift | 5 crop đầu, dịch theo hai hướng đối xứng | 0,30 | 0,50 |
| shift_r15_l25 | như shift | 0,15 | 0,25 |
| shift_r15_l75 | như shift | 0,15 | 0,75 |
| shift_r45_l25 | như shift | 0,45 | 0,25 |
| shift_r45_l75 | như shift | 0,45 | 0,75 |

Các mức thấp và cao bằng 0,5 và 1,5 lần mức gốc. ρ điều khiển tỷ lệ chuẩn của gradient local so với tổng global và OSR. λ_R thay hướng gradient local qua L_E + λ_R L_R. Hệ số **chi phí** quan hệ trong solver giữ nguyên 0,5, khác với λ_R. Khóa heat temperature 0,5, mass 0,6/0,4, Sinkhorn ε 0,1, 30 vòng và hai vòng quan hệ. Giữ fusion 0,6 ảnh + 0,4 text, seed 2023, ngân sách L∞ 16 mức pixel, bước 1, momentum 0, ba CLIP B/16, B/32 và LAION g/14. Không thay crop phía target. Không dùng caption đánh giá, judge hoặc encoder held-out để chọn.

**Bán kính là giới hạn trên.** Trục dọc/ngang luân phiên theo parity của ID + bước tính từ 0 + chỉ số khung. Nếu không có khoảng trống cả hai phía thì thử trục kia. Dùng cùng biên độ khả thi cho hai dấu, không pad, không flip. Tọa độ đưa vào transport khớp chính xác crop đã dịch. Thay đổi cửa sổ có thể làm mất vật ở mép. Không gọi đây là phép giữ nguyên toàn cảnh.

| Cách lấy crop | Độ dịch trung bình (px) | IoU trung bình hai crop | Diện tích ảnh được ít nhất một crop phủ |
|---|---:|---:|---:|
| plain | — | — | 95,90% |
| paired0 | 0 | 1,000 | 91,77% |
| ±4 | 3,50 | 0,925 | 94,16% |
| **±8** | **6,02** | **0,874** | **95,64%** |
| ±12 | 7,78 | 0,841 | 96,57% |
| ±16 | 8,94 | 0,821 | 97,12% |

[Kiểm tra hình học](GEOMETRY.json) trên 8 × 50 bước, 2.000 khung gốc. Tại ±8 có 1.099 khung đạt đủ độ dịch, 22 khung không dịch được. Đây cũng là mức có độ phủ gần plain nhất trong bốn bán kính. Đã chọn ±8 trước khi đo. Chỉ ±8 đi vào lưới mô hình. Có thể tính lại bằng [audit_geometry.py](audit_geometry.py) mà không nạp CLIP.

**Quy tắc lựa chọn trước kết quả.** Smoke 2 cặp × 7 cấu hình × 3 bước, chỉ kiểm kỹ thuật. Lưới chính 8 × 7 × 50 = 2.800 bước. Chỉ xếp hạng sau khi đủ đúng 56 endpoint. Điểm chính là trung bình theo cặp của `fixed_panel.panel_D` cuối, càng thấp càng tốt. Trong mỗi cặp lấy trung bình khoảng cách 1 − cosine tới fusion target cố định qua ba surrogate và năm view gồm ảnh đầy đủ cùng bốn crop kiểm tra cố định. Đồng điểm thì xếp theo ID cấu hình. Báo riêng entity_cos và edge_cos thô, khác chỉ số recovery chuẩn hóa trong H6. Báo chênh ghép cặp và độ ổn định thứ hạng khi lần lượt bỏ từng cặp. Tám cặp chỉ dùng sàng lọc. Không tuyên bố thắng transfer từ vị trí số một.

**Giới hạn quy kết.** Cả bảy cấu hình đều bỏ photo. Phép so sánh T1 đo tác dụng thêm dịch sau khi đã bỏ photo. Để đo riêng việc bỏ photo cần thêm nhánh ERT gốc cùng crop và cùng ngân sách, ưu tiên tái dùng endpoint 300 bước đã xác minh. ZIP Exp27 hiện chỉ có endpoint cuối từng lượt và phần cuối log, không có panel_D năm view ở bước 50 cho cả tám cặp. Không so trực tiếp hai ngân sách.

## 3. Từ đo A/R đến thay đổi ERT

Khi kiểm sạch đạt, thử một thay đổi có thể tách riêng. Dùng plan ERT đã cố định gradient để gom **dense image features đã chiếu** theo cột thực thể, chuẩn hóa theo mass còn nhìn thấy. Giữ z ở hidden space cho L_E và L_R cũ. Dùng cùng phép đối chiếu A và R của [thiết kế](MECHANISM_vi.md) trong không gian image–text. Không kết luận vị trí thực thể bên nguồn trùng tọa độ ảnh đích. Phía nguồn cần dùng phân bố plan, phía đích dùng vùng đối chứng được khóa độc lập.

Đề xuất đo độ hụt bằng trung bình phần dương của chênh lệch điểm sạch trừ điểm hiện tại trên những mệnh đề đủ điều kiện. Chỉ so mệnh đề có đối chứng hợp lệ và đủ bằng chứng nhìn thấy. Khi thiếu bằng chứng, kênh đó bằng 0, báo cả số ca bị loại và kết quả toàn cohort. Dùng định danh không dựa vào thuộc tính đang kiểm. So với cách chỉ thêm cụm từ dài hơn và với đổi vai tại cùng tập node để phân biệt lợi ích bổ sung text với gán đúng chủ.

Kiểm theo thứ tự để tiết kiệm ngân sách. Trước hết đo dấu A/R và sự nhất quán giữa hai mẫu câu trên ảnh sạch. Nếu đạt, dùng thiết kế 2×2 gồm giữ nguyên, chỉ A, chỉ R có hướng, cả hai. Sau khi chuẩn hóa từng phần theo độ lớn gradient trên dev surrogate, thử hệ số tổng 0,1 và 0,3 so với phần local gốc, giữ cố định ρ của cả khối. Các hệ số này là đề xuất cho vòng sau, chưa chạy. Không đưa A/R vào cùng lượt thay crop đầu tiên. Khi kiểm xác nhận, thêm đối chứng hoán vị chủ hoặc vai trên cùng các mệnh đề và cùng chi phí.

## 4. Xác nhận transfer sau khi khóa

Dùng bank LLaVA độc lập, cùng mapping FOA, không chỉnh tham số theo kết quả trên 100–999. Giữ Exp29 Full đã khóa. Nếu dùng chung 100–999 với Exp29 thì phải khóa biến thể và giả thuyết trước khi mở kết quả mới, tái sử dụng các nhánh trùng fingerprint. Nếu đã xem kết quả để chọn, cần cohort xác nhận khác và ghi rõ.

- Đánh giá cùng 300 bước với ERT gốc và OT k-means 10V. So thêm plain với ERT gốc để tách ảnh hưởng tắt photo. Giữ chi phí encoder tương đương, báo thời gian và bộ nhớ. Chỉ dùng CLIP-L/14-336, SigLIP2-base và SO400M cho đo sau khi khóa.
- Mỗi VLM trong Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B và GPT-5.4 tự caption clean target. gpt-4o-mini đối chiếu caption của chính VLM đó trên hai ảnh. Tái dùng reference đúng hash ảnh và protocol. ASR chính ≥0,5, phụ ≥0,7. Giữ cả cặp không đủ mệnh đề trong mẫu số chung.
- Chỉ số chính là ΔAvgSim đều bốn VLM theo cặp so với ERT gốc. Mốc thực dụng đề xuất +0,02 như H7, cận dưới bootstrap cụm 95% >0, 10.000 mẫu seed 0. Sau khi đạt mới kiểm ưu thế so với OT theo thứ tự đã khóa. Báo ASR đồng thời, điểm thấp nhất trong bốn VLM, tất cả hiệu ứng theo model và CI. Không tuyên bố cải thiện nhất quán nếu có model giảm. Không quy gain cho A/R nếu chỉ tăng AvgSim mà không cải thiện gán thuộc tính hoặc vai trên nhóm đủ điều kiện.
- Giữ explicit trạng thái chưa rõ khi CI chứa 0, bác bỏ cải thiện dương nếu cận trên ≤0. Với kiểm cơ chế riêng, báo coverage, mất thực thể, bỏ sót, gán nhầm, sai vai và bất định trước khi xem điểm chung. Chưa đủ hai lớp để đo AUROC thì ghi không ước lượng được.
