# Exp16: cosine có dự báo AvgSim và ASR không?

## Kết luận

Trên 20 cặp Exp16, endpoint surrogate fused cosine chưa dự báo tốt caption AvgSim hoặc thành công ở ngưỡng 0,5. Có các mẫu cosine cao nhưng một VLM vẫn bỏ sót nội dung target. Dao động cosine cuối run có tồn tại, nhưng lấy trung bình 50 bước cuối không khôi phục tương quan mạnh. Chưa có repeated caption/judge hoặc repeated attack để định lượng riêng evaluation noise và run-to-run noise.

Nguồn: [E16_metrics.json](../E16_metrics.json), đã đọc lại đủ 20 trajectory/6.000 dòng và xác minh SHA từng file. [Script tái tạo](../analyze_e16_correlation.py), [metrics](metrics.json), [CSV 20 mẫu](per_pair.csv). Chỉ phân tích CPU trên dữ liệu đã lưu; không chạy model hoặc judge mới.

## Định nghĩa chính xác

X_i = 1 − D_i(step300), tức mean cosine của ba CLIP surrogate giữa full ADV và fixed target fusion normalize(0,6 image + 0,4 text). Đây không phải image-only cosine, không phải cosine trên các VLM đánh giá và không phải judge score.

Y_i = mean ba judge scores trên cùng pair. ASR_i(t) = số VLM có score ≥ t chia 3. Toàn tập có ASR ≥ 0,5 là 56/60, nhưng chỉ có 20 image pairs độc lập để resample. Không thể lấy một scalar ASR toàn tập rồi tính correlation; ở đây correlation dùng success fraction từng pair hoặc success indicator riêng mỗi VLM.

D lấy sau update; không trộn với G/O/crop cosine trước update. Từng pair có target khác nhau. Đây là tương quan giữa các pair trên một method, không phải đo tác động nhân quả của việc tăng cosine trong cùng ảnh.

## Correlation với caption score

| Outcome | Pearson r | Bootstrap 95% cho r | Spearman rho |
|---|---:|---|---:|
| Mean score ba VLM | 0,091 | [−0,218; 0,437] | 0,148 |
| Qwen3-VL score | 0,053 | [−0,425; 0,567] | −0,034 |
| InternVL3 score | 0,118 | [−0,120; 0,530] | 0,304 |
| GPT-5 score | 0,018 | [−0,260; 0,334] | 0,122 |

Spearman 95% của mean score là [−0,297; 0,536]; các model riêng cũng chứa 0. Khoảng được tính bằng 10.000 bootstrap pair IDs, seed 20261204, chưa chỉnh nhiều so sánh; đây là exploratory estimation, không phải benchmark xác nhận ngoài tập này. Pearson r² của mean score khoảng 0,0082 trong simple in-sample linear fit; không diễn giải thành explained variance ngoài mẫu hoặc quan hệ nhân quả.

Bỏ lần lượt từng pair cho Pearson mean-score nằm trong [−0,001; 0,191]. Vì vậy không có một outlier duy nhất đang che một quan hệ tuyến tính mạnh rõ ràng trong các kiểm tra này. Tuy nhiên, n20 nhỏ và score bị lượng tử hóa nên khoảng bất định vẫn rộng.

![Scatter từng pair, đỏ là có failure hoặc failure của model](cosine_vs_scores.png)

Panel mean-score tô đỏ nếu ít nhất một model fail, không phải nếu mean score dưới 0,5. Ba panel còn lại tô đỏ theo score riêng model. Mỗi panel có 20 điểm, labels là pair ID. Các nhãn gần nhau cần đối chiếu CSV để tránh đọc nhầm.

## Correlation với ASR

| Ngưỡng | Số thành công | Pearson với success fraction từng pair | Spearman |
|---|---:|---:|---:|
| ≥ 0,3 | 60/60 | Không xác định: outcome hằng số | Không xác định |
| ≥ 0,5 | 56/60 | −0,123 | −0,065 |
| ≥ 0,7 | 49/60 | 0,045 | 0,139 |

Ngưỡng 0,5 chỉ có bốn failure trên bốn pair; Qwen/GPT mỗi model chỉ fail một pair, InternVL fail hai. Pearson với success indicator riêng từng model lần lượt −0,112/−0,110/+0,038. Không dùng các số sparse này để kết luận inverse relation hoặc chọn ngưỡng cosine. Script không công bố CI cho binary outcome có dưới 5 pair ở nhóm thiểu số vì bootstrap dễ tạo sample chỉ có một class.

Nhóm có failure có mean cosine 0,81842; nhóm success cả ba có 0,81122. Pooled descriptive AUC để dùng cosine phân biệt success/failure là 0,460 (có ties). AUC này gộp score phụ thuộc cùng pair, chỉ là mô tả; không phải validated failure detector hay threshold đã cross-validate.

## Noise: đã đo gì?

| Phiên bản surrogate cosine / diagnostic | Pearson với mean score |
|---|---:|
| Cosine bước 300 | 0,091 |
| Mean cosine 50 bước cuối | 0,095 |
| Best cosine từng pair trong 300 bước | 0,104 |
| Cosine gain từ bước 1 tới 300 | 0,209 |
| D std trong 50 bước cuối | −0,034 |
| D endpoint regret so với best đã quan sát | 0,109 |

Tất cả các khoảng bootstrap tương ứng đều chứa 0. Mean late50 std của D là 0,00298; endpoint regret trung bình 0,00474. Đây là trajectory variation có cả drift và thay đổi do crop/photo/controller, không phải phép đo noise độc lập hoặc standard error của D300.

Best/late50 cosine chỉ được dùng để kiểm tra độ nhạy của proxy. Caption đang được chấm vẫn là ảnh bước 300; chưa có caption của best-cosine checkpoint nên không kết luận chọn best step làm caption tốt hơn.

Các nguồn bất định còn lại:

- Judge score trong artifact có bước rời rạc 0,1; một thay đổi 0,4→0,5 có thể đổi ASR. Không có repeated judgments để biết độ lặp lại.
- Cùng ảnh tạo caption khác nhau giữa Qwen/InternVL/GPT. Đây là model dependence quan sát được, không tự gọi là random noise.
- Không có repeated attack theo seed/runtime ở Exp16 để ước lượng variability của method.
- Cosine chỉ nằm trong một khoảng tương đối hẹp khoảng 0,759–0,852 trên các endpoint đã attack. Kết quả không mô tả tương quan trên toàn đường clean→ADV hoặc toàn population ảnh.

## Hard cases và proxy–semantic mismatch

| Pair | Cosine cuối | Qwen / InternVL / GPT | Mean score | Điều cần kiểm tra |
|---|---:|---|---:|---|
| 00 | 0,8241 | 0,4 / 0,8 / 0,5 | 0,567 | Qwen chuyển toy/tugging thành toothbrush/teeth-cleaning |
| 07 | 0,8229 | 0,8 / 0,4 / 0,5 | 0,567 | InternVL tập trung stone building/sign/window, mất broader street/clock-tower relation |
| 10 | 0,8088 | 0,6 / 0,6 / 0,4 | 0,533 | GPT giữ boats nhưng bỏ lakeside/trees/shore, chuyển sang crowded marina |
| 16 | 0,8178 | 0,8 / 0,4 / 0,7 | 0,633 | InternVL giữ oranges/baskets nhưng thiếu lemon và blue woven basket |
| 18 | 0,7587 | 0,9 / 0,7 / 0,8 | 0,800 | Cosine thấp nhất nhưng success cả ba; phản ví dụ cho dùng cutoff cosine |

Case 00 là hard case ở Qwen: E1 0,2, E16 0,4, nhưng baseline 0,8 nên không phải bất khả thi. Case 07 InternVL: baseline 0,3, E1 0,5, E16 0,4; case 16 InternVL: baseline 0,3, E1 0,5, E16 0,4. Hai case này khó lặp lại trong những control đã kiểm tra. Case 10 GPT là regression của E16: baseline/E1 đều 0,7 nhưng E16 0,4. Không gọi cả bốn là pair-intrinsic difficulty đã được chứng minh.

Xem [gallery ảnh và caption](../E16_images_captions.html), hoặc mở thẳng [00](../E16_images_captions.html#pair0000), [07](../E16_images_captions.html#pair0007), [10](../E16_images_captions.html#pair0010), [16](../E16_images_captions.html#pair0016). Caption mô tả là đầu ra model/reference benchmark, không phải independent human annotation.

## Hệ quả cho cải tiến

Không dùng D thấp làm bằng chứng method sẽ có ASR/AvgSim cao, không chọn hyperparameter/checkpoint chỉ theo raw cosine. Giữ D để kiểm tra tối ưu có hoạt động; dùng đúng benchmark endpoint để đo transfer. Đối với hard cases, phải tách object xuất hiện với attribute/action/relation được giữ; một scalar global fusion có thể cho cùng giá trị ở các caption rất khác nhau. Dữ liệu hiện tại chưa xác định embedding anisotropy, gradient conflict hoặc judge noise là nguyên nhân của proxy gap.

Để phân biệt noise với thất bại ổn định, nghiên cứu sau có thể khóa trước một panel gồm cả failures và matched successes rồi lặp caption/judge hoặc seed, giữ reference/model/prompt identities. Các phép đo đó chưa thực hiện; không suy độ tin cậy từ một lần chấm.
