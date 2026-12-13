# AvgSim tăng có đi cùng nhiều cặp FOA đạt ngưỡng trên cả ba VLM?

**Mục tiêu nghiên cứu.** Kiểm tra trên hai nhánh lịch sử E1 và E16 liệu chênh lệch AvgSim có cùng chiều với chênh lệch số cặp ảnh mà cả ba VLM đều đạt ngưỡng caption. Giả thuyết mô tả là E16 có AvgSim cao hơn và có nhiều cặp đạt trên cả ba VLM hơn E1. Đây là phân tích hồi cứu vì đã biết điểm gộp khi chọn hai nhánh.

## Kết quả trên cùng 20 cặp FOA

Mỗi nhánh có 20 cặp × 3 VLM (Qwen, InternVL và GPT-5). Mỗi điểm do gpt-4o-mini chấm caption trên ảnh đánh giá so với caption của chính VLM đó trên ảnh đích sạch. AvgSim lấy trung bình 60 điểm. Phép đếm theo cặp yêu cầu cả ba điểm của cùng cặp đạt ngưỡng. Giữ cố định toàn bộ điểm và chỉ đổi cách xử lý giá trị đúng bằng 0,5. [Ma trận điểm](../final_log_problem_audit_20261204/failure_matrix.csv) · [Định nghĩa benchmark](../image_embedding_method_synthesis_20261205/EVIDENCE_CHECK.md)

| Nhánh | AvgSim | Lượt ≥ 0,5 | Cặp có cả 3 VLM ≥ 0,5 | Lượt > 0,5 | Cặp có cả 3 VLM > 0,5 |
|---|---:|---:|---:|---:|---:|
| E1 | 0,7383 | 59/60 | 19/20 | 52/60 | 14/20 |
| E16 | 0,7433 | 56/60 | 16/20 | 52/60 | 14/20 |

Theo quy ước chính của repo (≥ 0,5), E16 tăng 0,0050 AvgSim và có ít hơn ba cặp đạt trên cả ba VLM. Cả ba cặp này đều chuyển từ ba VLM đạt ở E1 xuống hai ở E16. Theo dấu > của O-Attack, hai nhánh bằng nhau ở cả hai phép đếm. Chỉ 12 trong 14 cặp đạt trên cả ba VLM là chung cho hai nhánh. Có hai cặp chỉ E1 đạt và hai cặp chỉ E16 đạt. E1 có bảy điểm đúng bằng 0,5, E16 có bốn. Chênh lệch ba lượt theo quy ước chính đến hoàn toàn từ nhóm điểm bằng ngưỡng. [Quy tắc của O-Attack](../../papers/O-Attack.md#L898)

## Đọc kết quả cùng với EDA về embedding, pixel và loss

- **Embedding.** Ở cặp 0009, cả bốn nhánh so với E1 đều đưa embedding toàn ảnh gần đích hơn trong khi AvgSim của cặp giảm. InternVL từng mô tả hai con chó trên tuyết ở E1 và chỉ một con chó ở E18. Đây là một phản ví dụ trên một cặp dùng chung giữa bốn nhánh. [Phân tích ghép cặp và nguồn caption](../image_embedding_method_synthesis_20261205/REPORT_vi.md)
- **Pixel.** Ở E16, tương quan hạng trung bình giữa độ lớn gradient của nhiễu và biên ảnh tại cùng tọa độ là 0,0101 với đúng đích, 0,0187 với các đích khác và 0,2212 với đúng nguồn. Phép đo thấy liên hệ với cấu trúc nguồn. Vật thể có thể xuất hiện ở vị trí và tỷ lệ khác nhau nên kết quả này chưa xác định được lỗi hình dạng của vật đích. [EDA pixel trên PNG đã lưu](../target_shape_specificity_20261205/REPORT_vi.md)
- **Loss.** E22A2 cải thiện local loss so với bước đối chứng ở 120/120 phép so một bước. Chênh lệch AvgSim cuối so với E1 là −0,0217, với khoảng bootstrap ghép cặp 95% từ −0,0600 đến +0,0183. Loss phản ứng đúng theo phép đo cục bộ, còn dữ liệu caption chưa xác định được dấu của hiệu ứng tổng thể. [Audit đối chứng E22A2](../transfer_redesign_after_exp22_20261204/EXP22_AUDIT.md)

## Đối chiếu với năm paper

Đại lượng thay đổi ở đầu vào VLM là ảnh. Một số tác giả vẫn dùng text hoặc thông tin cục bộ làm tín hiệu trong nghiên cứu. O-Attack phân tích cả biểu diễn thị giác lẫn văn bản, MPCAttack kết hợp ngữ nghĩa ảnh và text. FOA đánh giá cả khớp đặc trưng cục bộ. Vì vậy không thể dùng mô tả “chỉ cải tiến toàn cục” cho cả nhóm. [O-Attack](../../papers/O-Attack.md) · [MPCAttack, CVPR 2026](https://arxiv.org/abs/2603.04846) · [FOA, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/540a3bf4863672cdaebfed69fa2ce335-Abstract-Conference.html)

| Nguồn | Chi tiết ảnh hưởng đến phép so |
|---|---|
| [IAU-FOA](../../papers/IAU-FOA_2026.md) | Tính cả điểm bằng 0,5. Bản mô tả ghi judge GPT-4o. |
| [SPARK](../../papers/SPARK.md) | Tính cả điểm bằng 0,5 và dùng judge thuộc họ Qwen. |
| [O-Attack](../../papers/O-Attack.md) | Phụ lục ghi điểm phải lớn hơn 0,5. |
| [PRAF-Attack](../../papers/PRAF-Attack.md) | Phần chữ ghi > 0,5 còn hình dùng ≥ 0,5. Hai cách đọc cho kết quả khác nhau trên panel của repo. |
| [MPCAttack](../../papers/MPCAttack.md) | Phần targeted ghi > 0,5. Trên Flickr30K có caption tham chiếu do người viết. |

**Kết luận.** Giả thuyết không được ủng hộ trên panel lịch sử. Tăng AvgSim ở E16 đi kèm ít cặp đạt hơn theo ngưỡng của repo và bằng số cặp đạt theo ngưỡng nghiêm ngặt. Kết quả chỉ mô tả hai nhánh, 20 cặp đã dùng khi phát triển và ba VLM đã chấm. Đổi dấu bất đẳng thức trên điểm cũ chỉ kiểm tra độ nhạy với quy ước ngưỡng. Việc tái lập điểm của một paper còn phụ thuộc judge, caption tham chiếu và tập ảnh.

Chạy lại từ thư mục gốc bằng `python experiments/foa_joint_caption_agreement/measure.py`. Script đọc điểm đã lưu và chạy trên CPU. [Mã phép đo](../../experiments/foa_joint_caption_agreement/measure.py)
