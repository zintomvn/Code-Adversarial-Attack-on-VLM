# Embedding nào đo được thay đổi caption giữa hai phiên bản OSR?

**Mục tiêu nghiên cứu.** Xác định phần nào của hệ đo embedding, pixel và loss giải thích được thay đổi AvgSim và ASR≥0,5 khi cùng một cặp FOA được chấm trên các VLM khác nhau. OSR là thành phần xử lý hướng đặc trưng nguồn. Trong chuỗi báo cáo này, chỉ số thành công ở đầu ra là ASR. AvgSim là điểm tương đồng caption của judge.

## Đọc năm paper theo câu hỏi thực nghiệm

| Paper | Tác giả thay đổi gì? | Điều cần phân biệt khi đọc kết quả FOA |
|---|---|---|
| [O-Attack](../../papers/O-Attack.md) | Khai thác biểu diễn ngữ nghĩa ở nhiều lớp, gồm cả hướng dẫn bằng văn bản. | Vector ảnh ở lớp cuối chỉ là một cách đọc ảnh. Điểm của các lớp khác cần chứng minh có thông tin bổ sung. |
| [MPCAttack, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Multi-Paradigm_Collaborative_Adversarial_Attack_Against_Multi-Modal_Large_Language_Models_CVPR_2026_paper.html) | Gộp biểu diễn từ nhiều kiểu encoder, dùng cả ảnh lẫn văn bản. | Sai lệch giữa các encoder và sai lệch giữa ảnh với caption là hai câu hỏi thực nghiệm khác nhau. |
| [IAU-FOA](https://arxiv.org/abs/2610.06977) | Đo khớp toàn ảnh và ghép cụm patch cục bộ. | Local loss có thể nhận ra các mảnh giống nhau trong khi quan hệ giữa các vật vẫn sai. |
| [PRAF](https://arxiv.org/abs/2605.09902) | Kết hợp ngữ nghĩa toàn ảnh qua nhiều độ phân giải với đặc trưng cục bộ ở lớp trung gian. | Kết quả của toàn bộ phương pháp chưa tách được tác dụng riêng của độ phân giải, lớp và patch. |
| [SPARK](https://arxiv.org/abs/2611.33414) | Học bộ khởi tạo và tinh chỉnh nhiễu, chuyển một phần chi phí sang huấn luyện. | So sánh ngân sách pixel cần tính riêng chi phí huấn luyện, suy luận và số lần gọi encoder. |

Điểm chung là ảnh đưa vào VLM đã thay đổi. Tín hiệu dùng trong nghiên cứu vẫn có thể là cục bộ hoặc có text. Trong repo, Exp3 đạt 0,6817 khi thêm text centroid. Exp12C đạt 0,6967 khi chỉ dùng ảnh cho thành phần hút về đích, trong khi OSR/controller còn dùng fusion. Hai kết quả đủ để giữ bank LLaVA cố định khi nghiên cứu phía ảnh. [Tổng hợp embedding và loss](../embedding_loss_synthesis_20261203/REPORT_vi.md)

## Phép đo mới trên các endpoint đã lưu

Ghép từng nhánh 300 bước với Exp1 theo ID cặp. Với mỗi cặp, tính mức cải thiện proxy bằng D cuối của Exp1 trừ D cuối của nhánh. D là khoảng cách toàn ảnh tới vector đích fusion. Tính riêng chênh lệch điểm caption, lấy trung bình trên Qwen, InternVL và GPT-5. Cột cùng/trái chiều đếm **cặp ảnh**. Cột ASR đếm lượt model–cặp vượt ngưỡng 0,5 tăng hoặc giảm ròng. Script kiểm tra đủ 20 ID và đối chiếu điểm Exp1 giữa các nguồn. [Script tái lập](paired_readout.py) · [Nguồn và cấu hình](EVIDENCE_CHECK.md)

| Nhánh so với Exp1 | Δ AvgSim | Δ số lượt đạt ngưỡng / 60 | Cùng chiều | Trái chiều | Hòa ở ít nhất một đại lượng |
|---|---:|---:|---:|---:|---:|
| E15, mở rộng vùng crop | −0,0167 | −4 | 12 | 6 | 2 |
| E16, giữ trạng thái pixel trong miền hợp lệ | +0,0050 | −3 | 6 | 8 | 6 |
| E18, giảm cường độ biến đổi quang học | −0,0333 | −2 | 11 | 6 | 3 |
| E22A2, thêm local loss trên patch | −0,0217 | −4 | 6 | 10 | 4 |

**Cặp 0009 cho cùng một phản ví dụ ở cả bốn nhánh.** Cả bốn đưa proxy toàn ảnh gần đích hơn Exp1, đồng thời điểm caption trung bình giảm. Trên InternVL, Exp1 mô tả đúng hai con chó và được 0,9. Exp18 chuyển sang một con chó cùng bối cảnh bọt/sàn và nhận 0,4. Với E16, InternVL vẫn đạt 0,9 nhưng Qwen giảm từ 0,8 xuống 0,7. Như vậy trên cùng một ảnh nguồn, có nhánh làm thay đổi nội dung rõ rệt, có nhánh chỉ thay đổi nhẹ ở một VLM. Đây là so sánh mô tả trên bốn can thiệp dùng chung đối chứng, cùng 20 cặp đã xem nhiều lần. [Caption gốc và diễn giải](../embedding_loss_synthesis_20261203/CAPTION_FINDINGS.md)

## Phần đáng giữ và bài học từ các nhánh yếu

- **Embedding.** Exp1 là mốc ASR của panel lịch sử (0,7383 và 59/60). Trong EDA khác trên 250 cặp OSRT10, tương quan riêng phần giữa cosine ảnh đích và điểm caption là +0,41 ở Qwen, +0,33 ở Gemma. Kết quả theo *mức điểm giữa các cặp* ủng hộ dùng đặc trưng ảnh để đo. Bảng trên kiểm tra câu hỏi khác, liệu *chênh lệch giữa hai method trên cùng cặp* có đi cùng chiều. Hai cách đo cho thấy vì sao một cosine có thể hữu ích để mô tả độ khó mà vẫn chọn nhầm nhánh ở một cặp cụ thể. [Ledger, Fusion EDA và base hiện tại](../../outputs/analysis/clip_eda_hypotheses.md)
- **Pixel.** E16 loại được trạng thái pixel ẩn vượt miền hợp lệ và đạt 0,7433 ở 56/60. So với E1, Qwen tăng 0,035, InternVL tăng 0,015, GPT-5 giảm 0,035. Nên giữ E16 làm đối chứng riêng cho miền pixel. E15 mở rộng độ phủ gradient nhưng đạt 0,7217. Độ phủ ghi nhận nơi ảnh thay đổi, còn số lượng vật, hành động và bối cảnh phải kiểm tra ở đầu ra. [EDA pixel và caption](../embedding_loss_synthesis_20261203/REPORT_vi.md)
- **Loss.** E22A2 làm local loss tốt hơn bước đối chứng ở 120/120 phép thử tại cùng trạng thái. Tuy vậy, mức tiến bộ của global loss kém hơn ở 84/120, của OSR kém hơn ở 115/120. Global loss vẫn giảm so với trước bước ở cả 120 lần. Với patch chuẩn hóa và vector đích cố định, khoảng cách Euclid bình phương ở nhánh này tương đương kéo patch về trung bình có trọng số của các prototype, nên ghép được đặc trưng riêng của vật chưa kiểm tra được ai đang cầm vật đó. Chưa thể quy mức giảm caption cho riêng cơ chế này. [Audit Exp22](../transfer_redesign_after_exp22_20261204/EXP22_AUDIT.md)
- **Loss và monitor.** MDIAG01 cho thấy hai đại lượng có thể đổi ngược chiều tại hai endpoint E16 đã chọn. Mẫu 0006 vẫn thành công ở ba VLM dù có xung đột gradient ảnh–text mạnh nhất trong ba mẫu. Kết quả ủng hộ ghi riêng loss trên crop và distance toàn ảnh khi giải thích một ca thất bại. [MDIAG01](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md)

## Hai nghiên cứu tiếp theo dùng ảnh cố định

1. **Kiểm tra giá trị bổ sung của vector ảnh qua tầng.** Phát triển phần đo của EDA-ML đã có trong ledger. Trên cùng các PNG, so hai phép dự báo chênh lệch AvgSim giữa các nhánh. Phép thứ nhất dùng thay đổi cosine tầng cuối. Phép thứ hai bổ sung thay đổi cosine của vector toàn ảnh ở một tầng trung gian ấn định trước, đo trong từng encoder với ảnh đích tương ứng. Giữ toàn bộ nhánh và VLM của mỗi cặp trong cùng phần chia dữ liệu. Báo sai số tuyệt đối ngoài mẫu và số cặp dự báo đúng chiều, kèm số hòa. Giữ riêng từng VLM và xác nhận trên cặp FOA chưa dùng phát triển. Nếu sai số ngoài mẫu không giảm, chưa có lý do coi tầng bổ sung là thước đo tốt hơn. Cách này phân biệt thông tin mới trong vector với việc đơn thuần có thêm một biến để khớp 20 cặp cũ.
2. **Đo lỗi ngữ nghĩa nào sống sót sau khi proxy cải thiện.** Chấm mù caption đã lưu của toàn bộ cặp theo ba mục có thể quan sát trên ảnh đích sạch: đúng số lượng vật, đúng hành động, đúng quan hệ/bối cảnh. Dùng người chấm độc lập, có lựa chọn “không xác định”, ghi độ đồng thuận và giữ riêng các reference mơ hồ. Đối chiếu với chênh lệch D và mức thay đổi pixel hiển thị trên PNG của cùng cặp. Báo cả trường hợp sửa đúng lẫn trường hợp làm mất chi tiết. Mục tiêu là kiểm tra liệu phản ví dụ 0009 có lặp lại trên cặp khác và VLM khác. Dùng cả mẫu thành công làm đối chứng để tránh gán nhầm một đặc điểm phổ biến cho riêng nhóm thất bại.

Đối chứng cho nghiên cứu mới là **OSRT_NOLOCAL**. Hash12 hiện có số đo held-out và đã bỏ qua native theo quyết định trong ledger. Điểm E1/E16 n20 ở trên thuộc panel lịch sử, không dùng để điền điểm native hash12 còn thiếu. Các phép encode đề xuất chạy ở MoLab, encoder held-out chỉ phục vụ đo. Benchmark tiếp tục dùng caption đích sạch của từng VLM làm reference và gpt-4o-mini làm judge. Hai nghiên cứu đề xuất đánh giá chất lượng phép đo. Kết quả thực thi mới trong báo cáo này chỉ gồm phép đối chiếu CPU trên endpoint đã lưu.
