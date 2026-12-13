# Cosine gần đích có giữ đúng hình dạng và cảnh đích trên các cặp FOA?

**Mục tiêu nghiên cứu.** Kiểm tra hai cách giải thích cho các caption sai dù embedding gần đích. Cách thứ nhất cho rằng thay đổi pixel thiếu cấu trúc của vật đích. Cách thứ hai cho rằng embedding và caption vẫn nhận ra loại vật nhưng đánh mất chi tiết phân biệt cảnh đích với một cảnh khác. Hai hiện tượng có thể cùng xuất hiện. Đường biên trong ảnh, vị trí của vật và quan hệ trong caption cần bằng chứng riêng.

## Các kết quả FOA ràng buộc cách giải thích

Trên panel lịch sử, mỗi nhánh dưới đây dùng 20 cặp FOA, 300 bước và ba VLM. Mỗi VLM sinh caption của ảnh đích sạch làm tham chiếu cho chính nó. AvgSim là trung bình điểm caption do `gpt-4o-mini` chấm. ASR là tỷ lệ lượt model–cặp đạt điểm **≥ 0,5**. OSR (*orthogonal source repulsion*) là thành phần xử lý hướng đặc trưng nguồn. Sáu mươi điểm đến từ 20 cặp ảnh. [Định nghĩa OSR trong sổ nghiên cứu](../../outputs/analysis/clip_eda_hypotheses.md) · [Định nghĩa chỉ số và số liệu đã đối chiếu](../image_embedding_method_synthesis_20261205/EVIDENCE_CHECK.md)

| Nhánh | AvgSim | Số lượt đạt ≥ 0,5 | Quan sát |
|---|---:|---:|---|
| Baseline OSRT + Local OT | 0,7300 | 56/60 | Mốc dùng cùng caption tham chiếu |
| Exp1 | 0,7383 | 59/60 | Nhiều lượt qua ngưỡng nhất trong bảng |
| Exp15 | 0,7217 | 55/60 | Mở rộng vùng crop và độ phủ gradient chưa đem lại điểm cao hơn Exp1 |
| Exp16 | 0,7433 | 56/60 | Giữ trạng thái pixel trong miền ảnh hợp lệ. Điểm trung bình tăng 0,0050 so với Exp1 nhưng ít hơn ba lượt qua ngưỡng |
| Exp22A2 | 0,7167 | 55/60 | Điểm caption thấp hơn Exp1 dù phép đo patch có phản ứng |

**Embedding.** Trong Exp16, “cosine” được báo cáo là cosine toàn ảnh trên surrogate với đích kết hợp ảnh và text. Trên 20 cặp, tương quan Pearson với điểm caption trung bình là 0,091, khoảng bootstrap 95% từ −0,218 đến 0,437. Ở cặp 0000, cosine 0,8241 nhưng Qwen nhận nhầm hành động cắn đồ chơi thành đánh răng và chỉ đạt 0,4. Cặp 0018 có cosine thấp nhất, 0,7587, nhưng cả ba VLM đạt từ 0,7 đến 0,9. Khoảng giá trị hẹp, điểm judge rời rạc và cỡ mẫu nhỏ đều quan trọng khi diễn giải. [Phân tích Exp16 theo từng ảnh và VLM](../per_experiment_diagnostics_20261204/e16_correlation/REPORT_vi.md)

Một phân tích khác trên 250 cặp OSRT10 cho thấy cosine với **ảnh** đích vẫn mang thông tin. Sau khi kiểm soát độ tương tự của cặp ảnh sạch và độ khớp caption, tương quan riêng phần với điểm Qwen là 0,41 và với Gemma là 0,33. Khi hỏi câu khác, liệu *đổi phương pháp trên cùng cặp* có làm cosine và điểm caption đổi cùng chiều hay không, tương quan giữa hai chênh lệch chỉ là 0,12–0,15 cho cosine ảnh trên ba encoder held-out. Các số của tập 250 lấy từ sổ kết quả đã đối chiếu trong repo. Chúng dùng encoder và tập ảnh khác với Exp16. [Báo cáo đối chiếu hai cách đo](../clip_eda_source_correlation_review_20261204/REPORT_vi.md)

**Chi tiết cảnh.** Cặp 0009 là phép so trực tiếp có cùng nguồn, cùng đích và cùng đối chứng. Ở cả E15, E16, E18 và E22A2, khoảng cách embedding toàn ảnh với đích đều giảm so với Exp1 trong khi AvgSim của cặp giảm. Riêng InternVL đi từ hai con chó trên tuyết ở Exp1 (0,9) sang một con chó và nền giống bọt ở E18 (0,4). Bốn nhánh dùng chung một cặp nên đây là một phản ví dụ lặp lại qua bốn điều kiện. [So sánh bốn nhánh](../image_embedding_method_synthesis_20261205/REPORT_vi.md) · [Caption đã chấm](../embedding_loss_synthesis_20261203/CAPTION_FINDINGS.md)

**Loss cục bộ.** Trong 120 phép so một bước, tính từ cùng trạng thái, local loss của E22A2 tốt hơn bước đối chứng ở 120 lần. Mức tiến bộ của thành phần global kém đối chứng ở 84 lần và thành phần OSR kém ở 115 lần. Ở cặp 0014, InternVL còn nhận ra ngựa nhưng bỏ mất người đang cưỡi. Điểm từ 0,9 xuống 0,5, vẫn được đếm là thành công. Như vậy phép đo patch đủ nhạy để ghi nhận thay đổi, còn điểm ASR theo ngưỡng có thể bỏ lọt lỗi quan hệ. Mức chênh AvgSim giữa E22A2 và Exp1 có khoảng bootstrap ghép cặp 95% từ −0,0600 đến 0,0183. Các kết quả này chưa xác định nguyên nhân của lỗi từng caption. [Audit Exp22 và caption cặp 0014](../transfer_redesign_after_exp22_20261204/EXP22_AUDIT.md)

## Phép đo mới trên pixel của 20 cặp Exp16

**Câu hỏi hẹp.** Ở đúng tọa độ mà nhiễu thay đổi mạnh, ảnh đích thật có xu hướng chứa biên rõ hơn 19 ảnh đích khác hay không? So với các đích khác giúp kiểm soát một phần việc nhiều ảnh có vùng chi tiết ở giữa khung. So thêm với chính ảnh nguồn giúp phát hiện trường hợp bị nhầm là tín hiệu từ đích.

Dữ liệu gồm 60 PNG RGB gốc của các cặp `0000–0019`, mỗi cặp có ảnh nguồn, ảnh đích và endpoint. Tất cả đều 224 × 224, không cần đổi kích thước. Mã băm byte của 60 PNG khớp biên nhận đã lưu. Mã băm RGB giải mã của 40 ảnh sạch cũng khớp mã băm đầu vào trong biên nhận. Độ lệch kênh màu lớn nhất giữa ảnh nguồn và endpoint bằng 16/255 ở từng cặp. Phép tính dùng ảnh đã lưu trên CPU. [Biên nhận và SHA-256 của gói ảnh](../exp15_18_20261203/full_attack_archive_verification.json) · [Gói PNG gốc](<C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/exp15_16_18_all60_attack_logs_images.zip>)

Lấy hiệu RGB có dấu giữa endpoint và ảnh nguồn, trong đơn vị pixel 0–255, dùng float64. Với ảnh hiệu, ảnh nguồn và ảnh đích, dùng cùng phép đổi độ sáng `Y = 0,299R + 0,587G + 0,114B` và giữ nguyên độ chính xác. Ở mỗi pixel trong phần 222 × 222 bên trong, tính sai phân trung tâm theo chiều ngang và dọc, mỗi hiệu chia hai, rồi lấy độ lớn gradient. Tính tương quan Spearman giữa hai bản đồ tại cùng tọa độ, dùng hạng trung bình khi hai giá trị bằng nhau. Mỗi cặp FOA đóng góp một giá trị vào trung bình. Biến thiên độ sáng có thể đến từ đường viền vật, vân bề mặt hoặc biên ở nền.

| Bản đồ biên đem so với bản đồ của nhiễu | Spearman trung bình |
|---|---:|
| Đúng đích của cặp | 0,01008 |
| Trung bình 19 đích còn lại | 0,01873 |
| Đúng nguồn của cặp | 0,22119 |
| Trung bình 19 nguồn còn lại | 0,01194 |

**Chênh lệch đúng đích trừ trung bình 19 đích khác là −0,00866.** Có 7 cặp dương, 13 cặp âm, 0 hòa. Cả 20 cặp có tương quan với chính nguồn cao hơn với chính đích. Hoán vị ID đích 100.000 lần bằng `numpy.random.default_rng(20261205).permutation(20)` với một bộ sinh duy nhất, cho phép ID giữ nguyên vị trí. Khoảng 95% ở giữa phân phối của *trung bình tương quan với đích được gán* là từ 0,00618 đến 0,03051. Giá trị quan sát là 0,01008. Kiểm định một phía cho giả thuyết **đúng đích cao hơn** cho p = 0,908 sau hiệu chỉnh cộng một. Khoảng hoán vị mô tả giá trị khi đổi nhãn đích.

| ID | Đúng đích trừ 19 đích khác | ID | Đúng đích trừ 19 đích khác |
|---|---:|---|---:|
| 0000 | −0,0073 | 0010 | −0,0154 |
| 0001 | +0,0063 | 0011 | +0,0012 |
| 0002 | +0,0463 | 0012 | +0,0118 |
| 0003 | −0,0078 | 0013 | −0,0456 |
| 0004 | −0,0095 | 0014 | −0,0332 |
| 0005 | +0,0355 | 0015 | −0,0292 |
| 0006 | −0,0080 | 0016 | −0,0283 |
| 0007 | +0,0449 | 0017 | −0,1059 |
| 0008 | −0,0274 | 0018 | −0,0128 |
| 0009 | +0,0288 | 0019 | −0,0176 |

**Diễn giải.** Trên Exp16 chưa thấy ưu thế của biên đúng đích tại cùng tọa độ. Biên của ảnh nguồn trùng với biên của nhiễu rõ hơn. Bản thân nhiễu cũng được tính bằng cách trừ ảnh nguồn, nên chênh lệch đó chưa xác lập cơ chế của VLM. Ở cặp 0009, điểm đúng đích của phép đo biên cao hơn trung bình đích khác (+0,0288), dù AvgSim của E16 thấp hơn Exp1 ở chính cặp này. Vật thể nằm lệch vị trí, khác tỷ lệ hoặc chỉ khác màu vẫn có thể mang tín hiệu nhận dạng mà phép đo độ sáng tại cùng tọa độ bỏ sót. Chưa có nhãn đường bao theo vật hoặc phép so theo vị trí vật cho panel này.

## Năm bài trong repo cho biết gì về hình dạng?

| Nguồn | Kết quả có liên quan | Giới hạn khi áp dụng vào FOA |
|---|---|---|
| [IAU-FOA, bảng V](https://arxiv.org/html/2610.06977v1) | Trên tập ablation 100 cặp và sáu VLM, bản đầy đủ đạt AvgSim 0,659, bản bỏ OT đạt 0,543. | Đây là bằng chứng có lợi cho đối sánh cục bộ trong cấu hình của tác giả. Bảng chấm caption không xác định patch nào là đường viền của vật. |
| [PRAF, §3.4 và bảng 4](https://arxiv.org/html/2605.09902v1) | So đặc trưng patch ở cùng chỉ số không gian. AvgSim giảm từ 0,627 xuống 0,608 khi bỏ chọn lọc patch. | Cùng chỉ số trên hai lưới có thể tương ứng với hai vật khác nhau. |
| [O-Attack, §3 và hình 3](https://arxiv.org/html/2609.33833v1) | Đo CKA trên 1.000 cặp ảnh–caption COCO sạch. Một số cặp lớp gần cuối có cấu trúc biểu diễn tương đồng hơn cặp lớp cuối. | CKA mô tả quan hệ giữa nhiều mẫu. Một giá trị CKA không xác nhận một ảnh đã giữ được số lượng vật hay hành động. |
| [MPCAttack, §4 và phụ lục](https://arxiv.org/html/2603.04846v3) | Tác giả dùng cả đặc trưng ảnh và văn bản. Benchmark mặc định lấy caption đích của chính VLM; Flickr30K dùng mô tả của người. | Khi cả bộ ảnh lẫn nguồn tham chiếu thay đổi, chênh điểm giữa hai benchmark không xác định hiệu ứng riêng của embedding. |
| [SPARK, hình 9 và bảng 8](https://arxiv.org/html/2611.33414v1) | Biến thể có loss huấn luyện và validation thấp hơn lại có ID-test AvgScore 0,468 so với 0,484, ASR 50,8% so với 53,4%. | Đây là ví dụ độc lập về đảo thứ hạng giữa loss đặc trưng và caption. Bảng không đo hình dạng của nhiễu. |

Trong nghiên cứu đảo ngược biểu diễn, Mahendran và Vedaldi cho thấy các lớp CNN giữ lại lượng thông tin hình học và quang học khác nhau. Ngay cả khi hai vector đơn vị có cùng cosine với một đích, chúng cũng chỉ cần có cùng hình chiếu lên hướng đích. Những thành phần vuông góc có thể khác nhau. Nhận định “ảnh nằm gần một ảnh thứ ba cụ thể” vì thế cần một ảnh so sánh thật hoặc một tập ứng viên đã khai báo. Một cosine đơn lẻ không định danh ảnh đó. [Mahendran & Vedaldi, CVPR 2015](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Mahendran_Understanding_Deep_Image_2015_CVPR_paper.html)

## Phép kiểm định tiếp theo cho lỗi “đúng loại vật, sai cảnh”

**Giả thuyết.** Một phần caption được judge cho qua ngưỡng vì gọi đúng loại vật, trong khi cùng caption đó cũng mô tả được một ảnh khác có số lượng hoặc quan hệ khác. Dự đoán có thể kiểm tra là khả năng phân biệt đích của caption endpoint sẽ thấp hơn khả năng phân biệt của caption đích sạch, kể cả trong nhóm đã qua ngưỡng. Đây là phép đo tính đặc hiệu của caption với ảnh đích. Nó bổ sung cho việc mã hóa lỗi số lượng, hành động và quan hệ đã được đề xuất trong repo. [Thiết kế chấm caption đã có](../image_embedding_method_synthesis_20261205/REPORT_vi.md)

1. Chọn cặp ảnh đích và ảnh so sánh từ các ảnh FOA sạch, trước khi mở caption endpoint hoặc xem cosine. Hai ảnh phải có cùng loại vật chính và khác nhau ở một chi tiết nhìn thấy được, chẳng hạn một con chó so với hai con chó. Ghi nhận các đích thiếu ảnh so sánh phù hợp. Chỉ dùng cặp 0009 để minh họa vì kết quả của nó đã được xem.
2. Hai người chấm độc lập đọc một caption đã ẩn tên VLM, nhánh và điểm judge. Cho xem hai ảnh sạch theo thứ tự ngẫu nhiên. Ghi một trong bốn lựa chọn “chỉ ảnh A”, “chỉ ảnh B”, “cả hai”, “không ảnh nào”, và chi tiết trong ảnh giúp quyết định. Trộn caption đích sạch của chính VLM vào cùng bài chấm. Trường hợp người chấm bất đồng hoặc caption đích sạch cũng mơ hồ phải được đếm và báo riêng.
3. Với từng VLM, báo số cặp mà caption đích sạch xác định đúng đích nhưng caption endpoint rơi vào mỗi lựa chọn còn lại. Báo cả hai nhóm trên và dưới ngưỡng 0,5, tỷ lệ đồng thuận và toàn bộ mẫu số. Khi gộp VLM, lấy lại mẫu theo ID cặp FOA và giữ các đánh giá cùng cặp đi chung. Nếu thiếu cặp đủ chuẩn, nêu số cặp còn lại và độ bất định.
4. Nếu caption endpoint và caption sạch phân biệt đích tương đương trên các cặp chưa dùng thiết kế, dữ liệu đó không ủng hộ giả thuyết mất chi tiết riêng của cảnh. Nếu caption sạch cũng thường hợp cả hai ảnh, độ chi tiết của tham chiếu là hạn chế cần báo. Nếu chỉ caption endpoint thường hợp cả hai, dù ASR cho qua, đó là bằng chứng trực tiếp của lỗi mà chỉ số theo ngưỡng bỏ sót. Phép thử vẫn không xác định pixel nào gây ra một từ trong caption.

Thiết kế mượn từ Winoground cách giữ cùng các thực thể trong khi thay đổi quan hệ để buộc phép đo phân biệt ý nghĩa. Diwan và cộng sự cho thấy độ rõ của vật nhỏ cũng có thể làm hỏng phép thử kiểu này, nên ghi riêng các trường hợp người chấm không đọc được chi tiết trên ảnh sạch. Benchmark chính tiếp tục dùng caption tham chiếu của chính VLM và `gpt-4o-mini`. Caption bank LLaVA độc lập chỉ dùng theo vai trò đã xác định trong audit FOA. [Winoground, CVPR 2022](https://arxiv.org/abs/2204.03162) · [Diwan và cộng sự, EMNLP 2022](https://aclanthology.org/2022.emnlp-main.143/)
